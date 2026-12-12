"""Obfuscated payloads that are NOT in the training seeds must still be blocked; tricky normals must pass."""
import pytest

from src.serving.schema import InspectRequest

EVASIONS = [
    ("/item", "id=1%2527%2520uNiOn%2520sElEcT%2520password%2520from%2520users--%2520-", "sqli"),  # double-encoded
    ("/item", "id=1'/**/OR/**/'1'='1", "sqli"),                                                  # comment spacing
    ("/item", "id=1'+or+sleep(5)%23", "sqli"),                                                   # time-based
    ("/item", "id=-1 UNION SELECT user(),database()-- -", "sqli"),
    ("/c", "x=%3CsVg%2FoNlOaD%3Dalert(1)%3E", "xss"),                                            # encoded + mixed case
    ("/c", "x=&lt;img src=x onerror=alert(1)&gt;", "xss"),                                       # HTML entities
    ("/c", "x=<IMG SRC=JaVaScRiPt:alert('XSS')>", "xss"),
    ("/c", "x=<iframe/src=javascript:alert(document.domain)>", "xss"),
]
NORMALS = [
    ("/", ""),  # no n-gram at all: must not fall back on lexical stats alone
    ("/index.php", ""),
    ("/socket.io/", "EIO=4&transport=polling&t=OqX1a2b"),
    ("/search", "q=O'Brien"),
    ("/search", "q=%C3%A1o+thun+nam"),
    ("/products", "id=123&page=2"),
    ("/comment", "c=I <3 it"),
    ("/search", "q=how to select a database"),
]


@pytest.mark.parametrize("path,query,kind", EVASIONS)
def test_evasion_blocked(predictor, path, query, kind):
    v = predictor.inspect(InspectRequest(ip="10.0.0.1", path=path, query=query))
    assert v.action == "block", v
    # CSIC/FWAF label their XSS/SQLi only as "anomalous", so that type name is also a correct catch
    assert v.attack_type in (kind, "anomalous"), v


LAB_LOGINS = [  # ordinary logins to the lab apps must never be blocked
    ("/login.php", "username=admin&password=password&Login=Login&user_token=5f2b1c0a9d8e7f6a5b4c3d2e1f0a9b8c"),
    ("/login", "username=an&password=Abc12345"),
    ("/rest/user/login", '{"email":"an@gmail.com","password":"MatKhau@2026"}'),
]


@pytest.mark.parametrize("path,body", LAB_LOGINS)
def test_lab_login_allowed(predictor, path, body):
    v = predictor.inspect(InspectRequest(ip="10.0.0.3", method="POST", path=path, body=body,
                                         headers={"Origin": "http://localhost:8080"}))
    assert v.action == "allow", v


@pytest.mark.parametrize("path,query", NORMALS)
def test_normal_allowed(predictor, path, query):
    v = predictor.inspect(InspectRequest(ip="10.0.0.2", path=path, query=query))
    assert v.action == "allow", v
