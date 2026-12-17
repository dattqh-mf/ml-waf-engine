"""Train, tune threshold on val, evaluate on test, export.

    python -m src.models.train --task payload|bruteforce|all
"""
import argparse
import json
from datetime import datetime

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.config import ROOT, load_config
from src.features.behavior_features import BF_FEATURES
from src.features.pipeline import build_feature_pipeline
from src.models.evaluate import attack_scores, evaluate, print_summary, save_reports
from src.models.export import save_bundle
from src.models.threshold_tuning import tune_threshold

CLASSIFIERS = {"logreg": LogisticRegression, "random_forest": RandomForestClassifier}


def _run_dir(task):
    return ROOT / "artifacts" / "reports" / f"{datetime.now():%Y%m%d_%H%M%S}_{task}"


def _append_history(task, metrics, tr):
    """One line per train run -> artifacts/reports/history.jsonl; dashboard shows the trend."""
    b = metrics["binary_attack_vs_normal"]
    row = {"ts": datetime.now().astimezone().isoformat(timespec="seconds"), "task": task,
           "n_train": int(len(tr)), "sources": tr["source"].value_counts().to_dict() if "source" in tr else {},
           **{k: b[k] for k in ("recall", "fpr", "f1", "precision", "pr_auc", "roc_auc")}}
    hist = ROOT / "artifacts" / "reports" / "history.jsonl"
    hist.parent.mkdir(parents=True, exist_ok=True)
    with hist.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, default=float) + "\n")


def _fit_tune_eval(name, model, tr, va, te, X, y, target_fpr):
    model.fit(tr[X], tr[y])
    classes = list(model.classes_)
    val_score, _ = attack_scores(model.predict_proba(va[X]), classes)
    thr = tune_threshold(va[y] != "normal", val_score, target_fpr)
    proba = model.predict_proba(te[X])
    metrics = evaluate(te[y], proba, classes, thr, te["source"] if "source" in te else None)
    metrics["data"] = {s: d[y].value_counts().to_dict() for s, d in (("train", tr), ("val", va), ("test", te))}
    if "source" in te:
        metrics["data_by_source"] = {s: d.groupby(["source", y]).size().unstack(fill_value=0).to_dict("index")
                                     for s, d in (("train", tr), ("val", va), ("test", te))}
    print_summary(name, metrics)
    for src, b in metrics.get("per_source", {}).items():
        fmt = lambda v: "  -   " if v is None else f"{v:.4f}"  # noqa: E731
        print(f"  {src:>12}: n={b['n']:>6}  recall={fmt(b['recall'])}  FPR={fmt(b['fpr'])}")
    metrics = json.loads(json.dumps(metrics, default=float))  # numpy scalars -> plain JSON types
    out = _run_dir(name)
    save_reports(metrics, te[y], proba, classes, out)
    _append_history(name, metrics, tr)
    print(f"  reports -> {out}")
    return thr, metrics


def train_payload():
    data, feats, mcfg = load_config("data_config"), load_config("feature_config"), load_config("model_config")
    proc = ROOT / data["processed_dir"]
    tr, va, te = (pd.read_csv(proc / f"{s}.csv", keep_default_na=False, dtype=str) for s in ("train", "val", "test"))
    pcfg = mcfg["payload"]
    algo = pcfg["algorithm"]
    model = Pipeline([("features", build_feature_pipeline(feats)),
                      ("clf", CLASSIFIERS[algo](**pcfg["params"][algo]))])
    thr, metrics = _fit_tune_eval("payload", model, tr, va, te, "text", "label", pcfg["target_fpr"])
    save_bundle(ROOT / mcfg["serving"]["payload_model"], model, thr, metrics, algorithm=algo,
                max_text_len=data["max_text_len"])
    print(f"  model -> {mcfg['serving']['payload_model']}")


def train_bruteforce():
    data, feats, mcfg = load_config("data_config"), load_config("feature_config"), load_config("model_config")
    files = sorted((ROOT / data["raw_dir"] / "sessions").glob("*.csv"))
    if not files:
        raise SystemExit("No session data in data/01_raw/sessions")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    s = data["split"]
    rest, te = train_test_split(df, test_size=s["test"], stratify=df.label, random_state=s["seed"])
    tr, va = train_test_split(rest, test_size=s["val"] / (1 - s["test"]), stratify=rest.label,
                              random_state=s["seed"])
    bcfg = mcfg["bruteforce"]
    model = RandomForestClassifier(**bcfg["params"])
    thr, metrics = _fit_tune_eval("bruteforce", model, tr, va, te, BF_FEATURES, "label", bcfg["target_fpr"])
    importance = dict(zip(BF_FEATURES, model.feature_importances_.round(4).tolist()))
    print("  feature importance:", importance)
    save_bundle(ROOT / mcfg["serving"]["bruteforce_model"], model, thr, metrics,
                features=BF_FEATURES, window_sec=feats["bruteforce"]["window_sec"], feature_importance=importance)
    print(f"  model -> {mcfg['serving']['bruteforce_model']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["payload", "bruteforce", "all"], default="all")
    task = ap.parse_args().task
    if task in ("payload", "all"):
        train_payload()
    if task in ("bruteforce", "all"):
        train_bruteforce()


if __name__ == "__main__":
    main()
