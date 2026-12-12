"""Group-aware train/val/test split -> data/03_processed/{train,val,test}.csv.

Rows sharing a `group` (e.g. mutations of one seed payload) never cross splits, so val/test measure
generalisation to attack families the model has not seen instead of memorisation.
"""
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from src.config import ROOT, load_config


def group_split(df: pd.DataFrame, val: float, test: float, seed: int):
    rest_idx, test_idx = next(GroupShuffleSplit(test_size=test, random_state=seed).split(df, groups=df.group))
    rest, te = df.iloc[rest_idx], df.iloc[test_idx]
    tr_idx, val_idx = next(GroupShuffleSplit(test_size=val / (1 - test), random_state=seed)
                           .split(rest, groups=rest.group))
    tr, va = rest.iloc[tr_idx], rest.iloc[val_idx]
    for a, b in ((tr, va), (tr, te), (va, te)):
        assert not set(a.group) & set(b.group), "group leaked across splits"
    for name, part in (("train", tr), ("val", va), ("test", te)):
        if part.label.eq("normal").all() or not part.label.eq("normal").any():
            raise SystemExit(f"{name} split needs both normal and attack rows; add data or change ratios")
    return tr, va, te


def main():
    cfg = load_config("data_config")
    proc = ROOT / cfg["processed_dir"]
    df = pd.read_csv(proc / "payloads.csv", keep_default_na=False, dtype=str)
    s = cfg["split"]
    splits = dict(zip(("train", "val", "test"), group_split(df, s["val"], s["test"], s["seed"])))
    for name, part in splits.items():
        part.to_csv(proc / f"{name}.csv", index=False)
    print(pd.DataFrame({k: v.label.value_counts() for k, v in splits.items()}).fillna(0).astype(int).to_string())


if __name__ == "__main__":
    main()
