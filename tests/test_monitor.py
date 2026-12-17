import json

import pandas as pd

from src.data.label_captured import DVWA_PAGES, label_events
from src.data.parser import build_interim


def test_label_captured_uses_ip_and_page_never_verdict():
    ev = lambda ip, path, q="", action="allow": {"ip": ip, "path": path, "query": q, "body": "", "action": action}  # noqa: E731
    df = label_events([
        ev("10.0.0.1", "/vulnerabilities/sqli/", "id=1", action="block"),  # benign IP: normal even if WAF blocked it
        ev("10.0.0.9", "/vulnerabilities/sqli/", "id=1' or 1=1-- -"),      # attacker on mapped page, WAF missed it
        ev("10.0.0.9", "/vulnerabilities/exec/", "ip=1;id"),
        ev("10.0.0.9", "/index.php"),                                         # attacker, unmapped page: skipped
        ev("10.0.0.5", "/vulnerabilities/sqli/", "id=2"),                     # unknown IP: skipped
    ], attackers={"10.0.0.9"}, benign={"10.0.0.1"}, pages=DVWA_PAGES)
    assert df[["payload", "label"]].values.tolist() == [
        ["/vulnerabilities/sqli/?id=1", "normal"],
        ["/vulnerabilities/sqli/?id=1' or 1=1-- -", "sqli"],
        ["/vulnerabilities/exec/?ip=1;id", "cmdi"]]


def test_repeated_benign_traffic_is_capped():
    # socket.io polling: cùng path+tham số, chỉ khác giá trị t/sid -> phải bị chặn, không ngập lớp normal
    ev = lambda i: {"ip": "10.0.0.1", "path": "/socket.io/", "query": f"EIO=4&transport=polling&t=x{i}&sid=s{i}", "body": ""}  # noqa: E731
    df = label_events([ev(i) for i in range(50)], attackers=set(), benign={"10.0.0.1"}, pages={})
    assert len(df) == 5  # NORMAL_CAP, không phải 50
from src.serving.monitor import Monitor, redact
from src.serving.schema import InspectRequest, Verdict


def test_redact_masks_secrets_only():
    assert redact("username=admin&password=hunter2&Login=Login") == "username=admin&password=***&Login=Login"
    assert redact("user_token=abc123&id=1") == "user_token=***&id=1"
    assert redact("q=password reset") == "q=password reset"


def test_monitor_counts_timeline_and_capture(tmp_path):
    m = Monitor(tmp_path)
    t0 = 1_700_000_000.0
    m.record(InspectRequest(ip="1.1.1.1", path="/a", query="id=1"), Verdict(action="allow", score=0.1, reason="ok"), t0)
    m.record(InspectRequest(ip="2.2.2.2", method="POST", path="/login", body="username=a&password=secret"),
             Verdict(action="block", attack_type="bruteforce", score=0.9, reason="x", latency_ms=3.0), t0 + 61)
    s = m.snapshot(minutes=5, now=t0 + 61)
    assert s["totals"] == {"requests": 2, "blocked": 1, "allowed": 1}
    assert s["by_type"] == {"bruteforce": 1}
    assert len(s["timeline"]) == 5 and s["timeline"][-1].get("bruteforce") == 1 and s["timeline"][-2].get("allowed") == 1
    assert s["recent"][0]["ip"] == "2.2.2.2"  # newest first
    lines = [json.loads(x) for f in tmp_path.glob("*.jsonl") for x in f.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 2 and "secret" not in json.dumps(lines)


def test_build_interim_reads_declared_sources(tmp_path):
    (tmp_path / "hp").mkdir()
    pd.DataFrame({"payload": ["a", "<b>", "c", "d"], "attack_type": ["norm", "xss", "path-traversal", "weird"]}) \
        .to_csv(tmp_path / "hp" / "p.csv", index=False)
    (tmp_path / "good.txt").write_text("/x\n/y\n/z\n", encoding="utf-8")
    (tmp_path / "csic").mkdir()
    (tmp_path / "csic" / "normalTraffic.txt").write_text("GET http://h/a?b=1 HTTP/1.1\nHost: h\n\n\n", encoding="utf-8")
    cfg = {"raw_dir": str(tmp_path), "max_text_len": 100, "split": {"seed": 0}, "sources": [
        {"name": "hp", "glob": "hp/*.csv", "format": "csv", "text_col": "payload", "label_col": "attack_type",
         "label_map": {"norm": "normal", "xss": "xss", "path-traversal": "path_traversal"}},
        {"name": "good", "glob": "good.txt", "format": "lines", "label": "normal", "max_rows": 2},
        {"name": "csic", "glob": "csic/*.txt", "format": "csic"},
        {"name": "missing", "glob": "nope/*.csv"},
        {"name": "off", "enabled": False, "glob": "good.txt", "format": "lines", "label": "xss"},
    ]}
    df = build_interim(cfg)
    assert df.groupby("source").size().to_dict() == {"csic": 1, "good": 2, "hp": 4}
    assert df[df.source == "hp"].label.tolist() == ["normal", "xss", "path_traversal", "__unmapped__"]
    assert df[df.source == "csic"].iloc[0].to_dict() | {"group": None} == \
        {"text": "/a?b=1", "label": "normal", "source": "csic", "group": None}
    assert df.group.is_unique
