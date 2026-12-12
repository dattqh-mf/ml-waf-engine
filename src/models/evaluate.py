import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import (ConfusionMatrixDisplay, PrecisionRecallDisplay,  # noqa: E402
                             average_precision_score, classification_report, confusion_matrix,
                             f1_score, precision_recall_curve, precision_score, recall_score,
                             roc_auc_score, roc_curve)

NORMAL = "normal"


def attack_scores(proba, classes):
    """-> (attack score = 1 - P(normal), most likely attack type) per row."""
    classes = list(classes)
    n = classes.index(NORMAL)
    attack = np.array(proba, dtype=float)
    score = 1 - attack[:, n]
    attack[:, n] = -1
    return score, np.array(classes)[attack.argmax(1)]


def decide(proba, classes, threshold):
    score, types = attack_scores(proba, classes)
    return np.where(score >= threshold, types, NORMAL)


def _binary(y_bin, score, threshold) -> dict:
    p_bin = score >= threshold
    tn, fp, fn, tp = confusion_matrix(y_bin, p_bin, labels=[False, True]).ravel()
    both = 0 < y_bin.sum() < len(y_bin)  # AUCs need both classes present
    return {
        "n": int(len(y_bin)), "n_attack": int(y_bin.sum()),
        "precision": precision_score(y_bin, p_bin, zero_division=0),
        "recall": recall_score(y_bin, p_bin, zero_division=0) if y_bin.any() else None,
        "f1": f1_score(y_bin, p_bin, zero_division=0),
        "fpr": fp / (fp + tn) if fp + tn else None,
        "roc_auc": roc_auc_score(y_bin, score) if both else None,
        "pr_auc": average_precision_score(y_bin, score) if both else None,
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
    }


def _downsample(*arrays, n=200):
    idx = np.unique(np.linspace(0, len(arrays[0]) - 1, n).astype(int))
    return [np.round(a[idx], 4).tolist() for a in arrays]


def evaluate(y_true, proba, classes, threshold, sources=None) -> dict:
    y_true = np.asarray(y_true)
    score, _ = attack_scores(proba, classes)
    pred = decide(proba, classes, threshold)
    y_bin = y_true != NORMAL
    prec, rec, _ = precision_recall_curve(y_bin, score)
    fpr, tpr, _ = roc_curve(y_bin, score)
    bins = np.linspace(0, 1, 41)
    m = {
        "threshold": threshold,
        "n_test": int(len(y_true)),
        "binary_attack_vs_normal": _binary(y_bin, score, threshold),
        "per_class": classification_report(y_true, pred, labels=list(classes), output_dict=True, zero_division=0),
        "confusion_matrix": {"labels": list(classes),
                             "matrix": confusion_matrix(y_true, pred, labels=list(classes)).tolist()},
        # compact curves/histograms so the dashboard can redraw them without the test set
        "curves": {
            "pr": dict(zip(("recall", "precision"), _downsample(rec[::-1], prec[::-1]))),
            "roc": dict(zip(("fpr", "tpr"), _downsample(fpr, tpr))),
            "score_hist": {"bins": np.round(bins, 3).tolist(),
                           "normal": np.histogram(score[~y_bin], bins)[0].tolist(),
                           "attack": np.histogram(score[y_bin], bins)[0].tolist()},
        },
    }
    if sources is not None:
        sources = np.asarray(sources)
        m["per_source"] = {s: _binary(y_bin[sources == s], score[sources == s], threshold)
                           for s in sorted(set(sources))}
    return m


def save_reports(metrics: dict, y_true, proba, classes, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float), encoding="utf-8")

    cm = metrics["confusion_matrix"]
    ConfusionMatrixDisplay(np.array(cm["matrix"]), display_labels=cm["labels"]).plot(cmap="Blues")
    plt.title(f"Confusion matrix (threshold={metrics['threshold']:.3f})")
    plt.savefig(out_dir / "confusion_matrix.png", dpi=120, bbox_inches="tight")
    plt.close("all")

    score, _ = attack_scores(proba, classes)
    PrecisionRecallDisplay.from_predictions(np.asarray(y_true) != NORMAL, score, name="attack vs normal")
    plt.savefig(out_dir / "pr_curve.png", dpi=120, bbox_inches="tight")
    plt.close("all")


def print_summary(name: str, m: dict):
    b = m["binary_attack_vs_normal"]
    print(f"[{name}] threshold={m['threshold']:.4f}  precision={b['precision']:.4f}  recall={b['recall']:.4f}  "
          f"f1={b['f1']:.4f}  FPR={b['fpr']:.4f}  ROC-AUC={b['roc_auc']:.4f}  PR-AUC={b['pr_auc']:.4f}")
    cm = m["confusion_matrix"]
    print("  confusion matrix (rows=true, cols=pred):", cm["labels"])
    for label, row in zip(cm["labels"], cm["matrix"]):
        print(f"  {label:>12} {row}")
