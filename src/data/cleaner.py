"""Clean interim data -> data/03_processed/payloads.csv.

Text is stored raw; normalisation happens inside the model pipeline so serving gets it for free.
The normalised form is only used here as the dedupe key.
"""
import html
import re
import urllib.parse

import pandas as pd

from src.config import ROOT, load_config


def norm(s) -> str:
    """Decode multi-layer URL/HTML encoding, lowercase, strip SQL comments, collapse spaces."""
    s = str(s)
    for _ in range(3):  # attackers double/triple-encode (%2527); bounded so input can't loop us
        n = html.unescape(urllib.parse.unquote_plus(s))
        if n == s:
            break
        s = n
    s = re.sub(r"/\*.*?\*/", " ", s.lower())
    return re.sub(r"\s+", " ", s).strip()


def clean(df: pd.DataFrame, labels: list[str]) -> pd.DataFrame:
    n0 = len(df)
    df = df.copy()
    df["text"] = df.text.astype(str)
    df["label"] = df.label.astype(str).str.strip().str.lower()
    df = df[df.label.isin(labels)]
    n_label = len(df)
    df["key"] = df.text.map(norm)
    df = df[df.key != ""]
    n_empty = len(df)
    # same normalised text with different labels = label noise; drop every copy
    n_lab = df.groupby("key").label.nunique()
    df = df[~df.key.isin(n_lab[n_lab > 1].index)]
    n_conflict = len(df)
    df = df.drop_duplicates("key")
    print(f"clean: {n0} in | -{n0 - n_label} bad label | -{n_label - n_empty} empty | "
          f"-{n_empty - n_conflict} label conflicts | -{n_conflict - len(df)} duplicates | {len(df)} out")
    return df.drop(columns="key").reset_index(drop=True)


def main():
    cfg = load_config("data_config")
    df = pd.read_csv(ROOT / cfg["interim_dir"] / "requests.csv", keep_default_na=False, dtype=str)
    out = ROOT / cfg["processed_dir"] / "payloads.csv"
    clean(df, cfg["labels"]).to_csv(out, index=False)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
