"""Parse raw sources in data/01_raw into one table: data/02_interim/requests.csv (text,label,source,group).

Sources are declared in configs/data_config.yaml (`sources:`). Formats:
  csv    text_col/label_col (+ optional label_map, optional `group` column)
  lines  one payload per line, fixed `label`
  csic   CSIC 2010 raw HTTP dumps; file name containing "normal" -> normal, else anomalous
"""
import re
import urllib.parse

import pandas as pd

from src.config import ROOT, load_config

_REQUEST_START = re.compile(r"^(?=(?:GET|POST|PUT|DELETE|PATCH|HEAD|OPTIONS) \S+ HTTP/\d)", re.M)


def parse_http_request(raw: str) -> dict:
    """Raw HTTP request text -> {method, path, query, headers, body}."""
    head, _, body = raw.replace("\r\n", "\n").partition("\n\n")
    lines = head.strip("\n").split("\n")
    method, target, _ = lines[0].split(" ", 2)
    url = urllib.parse.urlsplit(target)  # handles absolute (CSIC) and relative targets
    headers = {}
    for line in lines[1:]:
        k, sep, v = line.partition(":")
        if sep:
            headers[k.strip().lower()] = v.strip()
    return {"method": method.upper(), "path": url.path or "/", "query": url.query,
            "headers": headers, "body": body.strip()}


def split_raw_requests(text: str) -> list[str]:
    return [p for p in _REQUEST_START.split(text) if p.strip()]


def request_to_text(path: str, query: str = "", body: str = "", max_len: int = 4096) -> str:
    """The exact string the model sees. Training and serving must both build it here."""
    s = path + (f"?{query}" if query else "") + (f" {body}" if body else "")
    return s[:max_len]


def _read_file(f, src: dict, max_len: int) -> pd.DataFrame:
    fmt = src.get("format", "csv")
    if fmt == "csic":
        reqs = [parse_http_request(r) for r in split_raw_requests(f.read_text(encoding="utf-8", errors="replace"))]
        return pd.DataFrame({"text": [request_to_text(r["path"], r["query"], r["body"], max_len) for r in reqs],
                             "label": "normal" if "normal" in f.stem.lower() else "anomalous"})
    if fmt == "lines":
        return pd.DataFrame({"text": f.read_text(encoding="utf-8", errors="replace").splitlines(),
                             "label": src["label"]})
    if fmt == "csv":
        d = pd.read_csv(f, keep_default_na=False, dtype=str)
        tc, lc = src.get("text_col", "payload"), src.get("label_col", "label")
        missing = {tc, lc} - set(d.columns)
        if missing:
            raise ValueError(f"{f}: missing columns {missing}, has {list(d.columns)}")
        df = pd.DataFrame({"text": d[tc], "label": d[lc].str.strip().str.lower()})
        if "label_map" in src:  # unmapped values become a bad label that cleaner drops
            m = {str(k).lower(): v for k, v in src["label_map"].items()}
            df["label"] = df.label.map(m).fillna("__unmapped__")
        if "group" in d:
            df["group"] = d["group"]
        return df
    raise ValueError(f"source {src['name']}: unknown format {fmt!r}")


def read_source(raw, src: dict, max_len: int, seed: int = 42) -> pd.DataFrame | None:
    files = sorted(raw.glob(src["glob"]))
    if not files:
        print(f"  skip {src['name']}: no files match {src['glob']}")
        return None
    parts = []
    for f in files:
        df = _read_file(f, src, max_len)
        if "group" not in df:
            df["group"] = f.stem + "_" + df.index.astype(str)
        parts.append(df)
    df = pd.concat(parts, ignore_index=True)
    if src.get("max_rows") and len(df) > src["max_rows"]:
        df = df.sample(src["max_rows"], random_state=seed)
    df["text"] = df.text.astype(str).str.slice(0, max_len)
    df["source"] = src["name"]
    df["group"] = src["name"] + ":" + df.group.astype(str)  # unique across sources
    return df


def build_interim(cfg: dict) -> pd.DataFrame:
    raw = ROOT / cfg["raw_dir"]
    parts = [read_source(raw, s, cfg["max_text_len"], cfg["split"]["seed"])
             for s in cfg["sources"] if s.get("enabled", True)]
    parts = [p for p in parts if p is not None]
    if not parts:
        raise SystemExit(f"No raw data in {raw}. Run `python -m src.data.synthetic` or add files.")
    return pd.concat(parts, ignore_index=True)[["text", "label", "source", "group"]]


def main():
    cfg = load_config("data_config")
    df = build_interim(cfg)
    out = ROOT / cfg["interim_dir"] / "requests.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"interim: {len(df)} rows from {df.source.nunique()} sources -> {out}")
    print(df.groupby(["source", "label"]).size().to_string())


if __name__ == "__main__":
    main()
