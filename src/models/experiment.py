"""So sánh TRƯỚC/SAU khi bổ sung dữ liệu — bằng chứng "model học được gì" cho hội đồng.

Huấn luyện 2 model payload trên CÙNG split, đánh giá trên CÙNG tập test:
  before = chỉ học `--baseline` sources (mặc định: synthetic)
  after  = học TẤT CẢ sources (public datasets + dữ liệu lab bạn thu được)

Delta recall/FPR trên cùng test.csv cho thấy việc bổ sung dữ liệu giúp bắt tấn công tốt hơn mà FPR
vẫn thấp. Ghi artifacts/reports/comparison.json cho tab "So sánh" của dashboard.

  python -m src.models.experiment                          # before=synthetic, after=all
  python -m src.models.experiment --baseline synthetic,csic2010
  python -m src.models.experiment --baseline-exclude custom   # before = tất cả TRỪ dữ liệu lab
"""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.config import ROOT, load_config
from src.features.pipeline import build_feature_pipeline
from src.models.evaluate import attack_scores, evaluate
from src.models.threshold_tuning import tune_threshold


def train_eval(tr, va, te, feats, pcfg):
    """Fit payload pipeline on tr, tune threshold on va, evaluate on te. -> (threshold, metrics)."""
    model = Pipeline([("features", build_feature_pipeline(feats)),
                      ("clf", LogisticRegression(**pcfg["params"]["logreg"]))])
    model.fit(tr.text, tr.label)
    classes = list(model.classes_)
    val_score, _ = attack_scores(model.predict_proba(va.text), classes)
    thr = tune_threshold(va.label != "normal", val_score, pcfg["target_fpr"])
    metrics = evaluate(te.label, model.predict_proba(te.text), classes, thr, te.source)
    metrics["threshold"] = thr
    return thr, metrics


def compare(tr, va, te, baseline: set, feats, pcfg) -> dict:
    """before = trained on `baseline` sources only; after = all sources. Same test set."""
    b_tr, b_va = tr[tr.source.isin(baseline)], va[va.source.isin(baseline)]
    if b_tr.empty or b_tr.label.nunique() < 2:
        raise SystemExit(f"baseline sources {sorted(baseline)} không đủ dữ liệu/lớp để train model 'before'")
    _, before = train_eval(b_tr, b_va, te, feats, pcfg)
    _, after = train_eval(tr, va, te, feats, pcfg)
    db, da = before["binary_attack_vs_normal"], after["binary_attack_vs_normal"]
    delta = {k: (da[k] - db[k]) if da[k] is not None and db[k] is not None else None
             for k in ("recall", "fpr", "f1", "precision", "pr_auc", "roc_auc")}
    return {
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "baseline_sources": sorted(baseline),
        "all_sources": sorted(tr.source.unique()),
        "test_counts": te.label.value_counts().to_dict(),
        "before": before,
        "after": after,
        "delta": delta,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--baseline", default="synthetic", help="Nguồn cho model 'before' (cách nhau dấu phẩy)")
    ap.add_argument("--baseline-exclude", default="", help="Thay vì --baseline: before = tất cả TRỪ các nguồn này")
    ap.add_argument("--out", default=str(ROOT / "artifacts" / "reports" / "comparison.json"))
    a = ap.parse_args()

    data, feats, mcfg = load_config("data_config"), load_config("feature_config"), load_config("model_config")
    proc = ROOT / data["processed_dir"]
    tr, va, te = (pd.read_csv(proc / f"{s}.csv", keep_default_na=False, dtype=str) for s in ("train", "val", "test"))
    all_src = set(tr.source.unique())
    baseline = (all_src - {s.strip() for s in a.baseline_exclude.split(",") if s.strip()}) if a.baseline_exclude \
        else {s.strip() for s in a.baseline.split(",") if s.strip()} & all_src

    result = compare(tr, va, te, baseline, feats, mcfg["payload"])
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, default=float), encoding="utf-8")

    b, af, d = result["before"]["binary_attack_vs_normal"], result["after"]["binary_attack_vs_normal"], result["delta"]
    print(f"baseline (before) = {result['baseline_sources']}")
    print(f"  before: recall={b['recall']:.4f}  FPR={b['fpr']:.4f}  F1={b['f1']:.4f}  PR-AUC={b['pr_auc']:.4f}")
    print(f"  after : recall={af['recall']:.4f}  FPR={af['fpr']:.4f}  F1={af['f1']:.4f}  PR-AUC={af['pr_auc']:.4f}")
    print(f"  delta : recall={d['recall']:+.4f}  FPR={d['fpr']:+.4f}  F1={d['f1']:+.4f}")
    print("per-source recall (before -> after):")
    for s in result["all_sources"]:
        rb = result["before"]["per_source"].get(s, {}).get("recall")
        ra = result["after"]["per_source"].get(s, {}).get("recall")
        f = lambda v: "  -   " if v is None else f"{v:.3f}"  # noqa: E731
        print(f"  {s:>12}: {f(rb)} -> {f(ra)}")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
