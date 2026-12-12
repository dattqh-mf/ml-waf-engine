import json

import httpx
import pytest
from fastapi.testclient import TestClient

import src.serving.proxy as proxy


@pytest.fixture
def lab(monkeypatch):
    """Proxy wired to a fake ML service (host 'waf') and fake app (host 'app')."""
    state = {"verdict": "allow", "status": 200, "location": None, "waf_down": False, "calls": []}

    def handler(req: httpx.Request):
        state["calls"].append(req)
        if req.url.host == "waf":
            if state["waf_down"]:
                raise httpx.ConnectError("down")
            if req.url.path == "/v1/inspect":
                return httpx.Response(200, json={"action": state["verdict"], "reason": "sqli payload"})
            return httpx.Response(200, json={"ok": True})
        h = [("set-cookie", "a=1"), ("set-cookie", "b=2")] + ([("location", state["location"])] if state["location"] else [])
        return httpx.Response(state["status"], headers=h, content=b"hello")

    monkeypatch.setenv("WAF_URL", "http://waf")
    monkeypatch.setenv("WAF_UPSTREAM", "http://app")
    monkeypatch.setattr(proxy, "client", httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    state["http"] = TestClient(proxy.app, follow_redirects=False)  # the proxy must pass 302s through untouched
    state["sent"] = lambda host, path: [c for c in state["calls"] if c.url.host == host and c.url.path == path]
    return state


def test_allowed_request_is_inspected_with_body_and_forwarded_raw(lab):
    r = lab["http"].post("/a%2Fb?id=1", content=b"username=x' or 1=1--", headers={"X-Real-IP": "6.6.6.6"})
    assert r.status_code == 200 and r.text == "hello" and r.headers["x-waf-action"] == "allow"
    assert r.headers.get_list("set-cookie") == ["a=1", "b=2"]
    sent = json.loads(lab["sent"]("waf", "/v1/inspect")[0].content)
    assert (sent["ip"], sent["path"], sent["query"], sent["body"]) == ("6.6.6.6", "/a%2Fb", "id=1", "username=x' or 1=1--")
    up = [c for c in lab["calls"] if c.url.host == "app"][0]
    assert up.url.raw_path == b"/a%2Fb?id=1" and up.content == b"username=x' or 1=1--"


def test_blocked_request_never_reaches_app(lab):
    lab["verdict"] = "block"
    r = lab["http"].get("/item?id=1' union select 1--")
    assert r.status_code == 403 and r.headers["x-waf-reason"] == "sqli payload"
    assert not [c for c in lab["calls"] if c.url.host == "app"]


def test_waf_down_fails_closed(lab):
    lab["waf_down"] = True
    assert lab["http"].get("/").status_code == 503
    assert not [c for c in lab["calls"] if c.url.host == "app"]


@pytest.mark.parametrize("status,location,ok", [(302, "login.php", False), (302, "index.php", True),
                                                (401, None, False), (200, None, True)])
def test_login_result_reported_from_app_response(lab, status, location, ok):
    lab["status"], lab["location"] = status, location
    lab["http"].post("/login.php", content=b"username=admin&password=x&Login=Login")
    assert json.loads(lab["sent"]("waf", "/v1/login-result")[0].content)["success"] is ok


def test_non_login_post_reports_nothing(lab):
    lab["http"].post("/comment", content=b"c=hi")
    assert not lab["sent"]("waf", "/v1/login-result")
