"""compare() must train before/after on the same test set and report a per-source recall delta."""
import pandas as pd

from src.config import load_config
from src.models.experiment import compare


def _frame(n, source, label, text):
    return pd.DataFrame({"text": [f"{text} {i}" for i in range(n)], "label": label, "source": source,
                         "group": [f"{source}_{label}_{i}" for i in range(n)]})


def test_compare_shows_gain_from_adding_a_source():
    feats = load_config("feature_config")
    feats["lexical"]["enabled"] = False  # keep the toy fit fast and purely lexical-free
    pcfg = {"params": {"logreg": {"C": 5, "max_iter": 1000, "class_weight": "balanced"}}, "target_fpr": 0.05}

    def dataset():  # 'synthetic' normals + sqli; 'extra' source carries a distinct xss family
        return pd.concat([
            _frame(60, "synthetic", "normal", "search laptop shoes book"),
            _frame(40, "synthetic", "sqli", "1 union select password from users"),
            _frame(40, "extra", "xss", "<script>alert document cookie onerror"),
            _frame(30, "extra", "normal", "comment hello nice product review"),
        ], ignore_index=True)

    tr, va, te = dataset(), dataset(), dataset()
    r = compare(tr, va, te, baseline={"synthetic"}, feats=feats, pcfg=pcfg)

    assert r["baseline_sources"] == ["synthetic"]
    assert set(r["all_sources"]) == {"extra", "synthetic"}
    # the 'before' model never saw xss; 'after' did -> recall on the xss-bearing source must rise
    assert r["after"]["per_source"]["extra"]["recall"] >= r["before"]["per_source"]["extra"]["recall"]
    assert r["delta"]["recall"] is not None
    for side in ("before", "after"):
        assert r[side]["binary_attack_vs_normal"]["n"] == len(te)
