import numpy as np
from sklearn.metrics import roc_curve


def tune_threshold(y_attack, score, target_fpr: float) -> float:
    """Max recall subject to FPR <= target_fpr on val.

    Many thresholds usually tie on that; take the middle of the tied range so the decision boundary
    keeps a margin on both sides instead of hugging the highest-scoring normal request.
    """
    fpr, tpr, thr = roc_curve(y_attack, score, drop_intermediate=False)
    ok = fpr <= target_fpr
    best = tpr[ok].max()
    if best == 0:
        return 1.0
    cand = thr[ok & (tpr == best)]
    cand = np.clip(cand, None, 1.0)  # thr[0] is +inf
    return float((cand.min() + cand.max()) / 2)
