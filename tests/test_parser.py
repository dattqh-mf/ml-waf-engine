import pandas as pd

from src.data.cleaner import clean, norm
from src.data.parser import parse_http_request, request_to_text, split_raw_requests
from src.data.split import group_split

GET = ("GET http://localhost:8080/tienda1/index.jsp?id=2&nombre=Jam%F3n HTTP/1.1\n"
       "User-Agent: Mozilla/5.0\nHost: localhost:8080\nCookie: JSESSIONID=ABC\n\n\n")
POST = ("POST http://localhost:8080/tienda1/miembros/editar.jsp HTTP/1.1\r\n"
        "Host: localhost:8080\r\nContent-Length: 27\r\n\r\nnombre=a'+or+'1'='1&pass=x\r\n\r\n")


def test_parse_get_absolute_url():
    r = parse_http_request(GET)
    assert (r["method"], r["path"], r["query"], r["body"]) == ("GET", "/tienda1/index.jsp", "id=2&nombre=Jam%F3n", "")
    assert r["headers"]["host"] == "localhost:8080"


def test_parse_post_body_with_crlf():
    r = parse_http_request(POST)
    assert r["method"] == "POST" and r["body"] == "nombre=a'+or+'1'='1&pass=x"


def test_split_raw_requests_csic_dump():
    reqs = split_raw_requests(GET + POST + GET)
    assert [parse_http_request(r)["method"] for r in reqs] == ["GET", "POST", "GET"]


def test_request_to_text_and_truncation():
    assert request_to_text("/a", "x=1", "b=2") == "/a?x=1 b=2"
    assert request_to_text("/a") == "/a"
    assert len(request_to_text("/a", "x" * 10_000, max_len=4096)) == 4096


def test_norm_multi_layer_decoding():
    assert norm("%2527%2520OR%25201%253D1") == "' or 1=1"
    assert norm("&lt;ScRiPt&gt;alert(1)") == "<script>alert(1)"
    assert norm("1'/**/UNION/**/SELECT+1") == "1' union select 1"
    assert norm("%25252525252527") != ""  # bounded loop terminates on deep encodings


def test_clean_drops_bad_rows_dupes_and_label_conflicts():
    df = pd.DataFrame({
        "text": ["a%20b", "a b", "x", "X", "", "y", "z"],
        "label": ["normal", "normal", "sqli", "xss", "normal", "bogus", " SQLI "],
        "group": list("abcdefg"), "source": "t",
    })
    out = clean(df, ["normal", "sqli", "xss"])
    assert sorted(out.text) == ["a%20b", "z"]  # dup 'a b' gone, x/X conflict gone, empty/bogus gone
    assert out.set_index("text").label["z"] == "sqli"


def test_group_split_has_no_group_leak():
    df = pd.DataFrame({"text": [str(i) for i in range(400)],
                       "label": ["normal" if i % 2 else "sqli" for i in range(400)],
                       "group": [f"g{i // 4}" for i in range(400)]})
    tr, va, te = group_split(df, 0.15, 0.15, 0)
    assert len(tr) + len(va) + len(te) == 400
    assert not set(tr.group) & set(te.group) and not set(va.group) & set(te.group)
