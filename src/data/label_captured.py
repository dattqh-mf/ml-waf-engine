"""Turn captured lab traffic (data/01_raw/captured/*.jsonl) into a labelled source: data/01_raw/csv/custom_captured.csv
(picked up by the `custom` source in data_config.yaml).

Labels come from WHO sent a request and WHERE it went, never from the WAF's own verdict
(training on its verdicts would teach the model its own mistakes):
  benign IP                       -> normal
  attacker IP + mapped page       -> that page's attack type (DVWA pages built in, add more with --map)
  attacker IP elsewhere / unknown -> skipped (review by hand)

    python -m src.data.label_captured --attacker 192.168.148.130 --benign 192.168.148.1 \
        --map /rest/user/login=sqli

Browse the same pages normally from a benign IP too: identical benign/attack strings (e.g. sqlmap's
baseline `id=1`) then conflict and the cleaner drops them instead of learning noise.
"""
import argparse
import json

import pandas as pd

from src.config import ROOT, load_config
from src.data.parser import request_to_text

DVWA_PAGES = {
    "/vulnerabilities/sqli": "sqli", "/vulnerabilities/sqli_blind": "sqli",
    "/vulnerabilities/xss_r": "xss", "/vulnerabilities/xss_s": "xss", "/vulnerabilities/xss_d": "xss",
    "/vulnerabilities/exec": "cmdi", "/vulnerabilities/fi": "path_traversal",
}


def label_events(events, attackers: set, benign: set, pages: dict) -> pd.DataFrame:
    rows = []
    for i, e in enumerate(events):
        path = e["path"].rstrip("/") or "/"
        if e["ip"] in benign:
            label, group = "normal", f"cap_normal_{i}"
        elif e["ip"] in attackers and path in pages:
            label, group = pages[path], f"cap_{e['ip']}_{path}"  # one attack session = one group, no split leak
        else:
            continue
        rows.append((request_to_text(e["path"], e["query"], e["body"]), label, group))
    return pd.DataFrame(rows, columns=["payload", "label", "group"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--attacker", nargs="+", default=[], help="attacker IPs (e.g. Kali)")
    ap.add_argument("--benign", nargs="+", default=[], help="IPs that only browsed normally")
    ap.add_argument("--map", nargs="*", default=[], metavar="PATH=LABEL", help="extra attacker page -> label")
    a = ap.parse_args()
    pages = {**DVWA_PAGES, **dict(m.split("=", 1) for m in a.map)}
    raw = ROOT / load_config("data_config")["raw_dir"]
    events = [json.loads(line) for f in sorted((raw / "captured").glob("*.jsonl"))
              for line in f.read_text(encoding="utf-8").splitlines() if line.strip()]
    df = label_events(events, set(a.attacker), set(a.benign), pages)
    out = raw / "csv" / "custom_captured.csv"
    df.to_csv(out, index=False)
    print(f"{len(events)} captured -> {len(df)} labelled ({len(events) - len(df)} skipped) -> {out}")
    print(df.label.value_counts().to_string())


if __name__ == "__main__":
    main()
