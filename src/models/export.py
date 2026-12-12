"""Save/load a model bundle: the full sklearn pipeline plus what serving needs to use it.

shortcut: joblib only; char n-gram TF-IDF + custom transformers don't convert cleanly to ONNX,
revisit (skl2onnx + onnxruntime) only if inference latency becomes the bottleneck.
"""
from datetime import datetime, timezone
from pathlib import Path

import joblib
import sklearn


def save_bundle(path: Path, model, threshold: float, metrics: dict, **extra):
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "model": model,
        "classes": list(model.classes_),
        "threshold": threshold,
        "metrics": metrics,
        "sklearn_version": sklearn.__version__,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **extra,
    }, path)


def load_bundle(path) -> dict:
    b = joblib.load(path)
    if b["sklearn_version"] != sklearn.__version__:
        print(f"warning: {path} trained with sklearn {b['sklearn_version']}, running {sklearn.__version__}")
    return b
