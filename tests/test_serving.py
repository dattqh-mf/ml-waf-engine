"""End-to-end through the FastAPI app: payload, CSRF, brute force, nginx /auth."""
import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def client(predictor, tmp_path_factory):  # predictor fixture skips when models are missing
    import os
    capture = tmp_path_factory.mktemp("capture")
    os.environ["WAF_CAPTURE_DIR"] = str(capture)  # keep test traffic out of data/01_raw/captured
    from src.serving.app import app
    with TestClient(app) as c:
        c.capture_dir = capture
        yield c
    del os.environ["WAF_CAPTURE_DIR"]


def test_dashboard_apis(client):
    assert "ML-WAF Monitor" in client.get("/dashboard").text
    assert client.get("/static/vendor/chart.umd.min.js").status_code == 200
    m = client.get("/api/model").json()
    assert m["payload"]["metrics"]["curves"]["roc"]["fpr"] and m["learned"]["per_class"]
    assert client.get("/api/compare").status_code == 200  # {} until experiment is run, never errors
    x = client.post("/api/explain", json={"text": "/item?id=1' union select password from users-- -"}).json()
    assert x["action"] == "block" and x["attack_type"] == "sqli"
    assert len(x["char_weights"]) == len(x["normalized"]) and x["contributions"]
    assert client.post("/api/explain", json={"text": ""}).status_code == 422
    client.post("/v1/inspect", json={"ip": "9.9.9.9", "path": "/s", "query": "q=1"})
    s = client.get("/api/stats").json()
    assert s["totals"]["requests"] >= 1 and s["recent"][0]["ip"] == "9.9.9.9"
    assert list(client.capture_dir.glob("*.jsonl"))


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_inspect_sqli_blocked_and_normal_allowed(client):
    v = client.post("/v1/inspect", json={"ip": "1.1.1.1", "path": "/item", "query": "id=1' or '1'='1"}).json()
    assert (v["action"], v["attack_type"]) == ("block", "sqli")
    v = client.post("/v1/inspect", json={"ip": "1.1.1.1", "path": "/search", "query": "q=laptop"}).json()
    assert v["action"] == "allow"


def test_inspect_rejects_invalid_input(client):
    assert client.post("/v1/inspect", json={"path": "/x"}).status_code == 422  # ip required


def test_csrf(client):
    post = {"ip": "3.3.3.3", "method": "POST", "path": "/transfer", "body": "to=bob&amount=10"}
    v = client.post("/v1/inspect", json={**post, "headers": {"Origin": "https://evil.com"}}).json()
    assert v["attack_type"] == "csrf"
    v = client.post("/v1/inspect", json={**post, "headers": {"Origin": "http://localhost:8080"}}).json()
    assert v["action"] == "allow"
    v = client.post("/v1/inspect", json=post).json()  # no Origin/Referer (curl, sqlmap): allowed unless require_origin
    assert v["action"] == "allow"
    ok = {**post, "headers": {"Origin": "http://localhost:8080", "X-CSRF-Token": "t1"}, "cookies": {"csrftoken": "t1"}}
    assert client.post("/v1/inspect", json=ok).json()["action"] == "allow"
    bad = {**ok, "headers": {"Origin": "http://localhost:8080", "X-CSRF-Token": "t2"}}
    assert client.post("/v1/inspect", json=bad).json()["reason"] == "CSRF token mismatch"


def test_bruteforce_blocked_after_rapid_failed_logins(client):
    login = {"ip": "6.6.6.6", "method": "POST", "path": "/login", "body": "username=admin&password=x",
             "headers": {"Origin": "http://localhost:8080"}}
    actions = [client.post("/v1/inspect", json=login).json()["action"] for _ in range(40)]
    assert actions[0] == "allow" and actions[-1] == "block"


def test_successful_login_is_not_bruteforce(client):
    login = {"ip": "7.7.7.7", "method": "POST", "path": "/login", "body": "username=an&password=x",
             "headers": {"Origin": "http://localhost:8080"}}
    assert client.post("/v1/inspect", json=login).json()["action"] == "allow"
    client.post("/v1/login-result", json={"ip": "7.7.7.7", "username": "an", "success": True})
    assert client.post("/v1/inspect", json={"ip": "7.7.7.7", "path": "/home"}).json()["action"] == "allow"


def test_nginx_auth_endpoint(client):
    hdr = {"X-Real-IP": "8.8.8.8", "X-Original-Method": "GET"}
    r = client.get("/auth", headers={**hdr, "X-Original-URI": "/vulnerabilities/sqli/?id=1'+union+select+user,password+from+users--+-"})
    assert r.status_code == 403 and r.headers["x-waf-reason"] == "sqli payload"
    r = client.get("/auth", headers={**hdr, "X-Original-URI": "/vulnerabilities/sqli/?id=1&Submit=Submit"})
    assert r.status_code == 200
