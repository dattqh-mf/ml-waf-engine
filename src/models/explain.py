"""What the payload model learned, and why it scored one request the way it did.

Logistic regression: contribution of feature j toward attack class k = x_j * (w_kj - w_normal,j),
i.e. how much it pushes the request from "normal" to that attack type.
Random forest: only global feature importances (no per-request attribution).
"""
import numpy as np

from src.models.evaluate import NORMAL, attack_scores


def feature_names(model) -> list[str]:
    return list(model.named_steps["features"].named_steps["union"].get_feature_names_out())


def _split(name):
    kind, _, feat = name.partition("__")
    return kind, feat


def top_features(model, classes, names, k=20) -> dict:
    clf = model.named_steps["clf"]
    if hasattr(clf, "coef_"):
        n = classes.index(NORMAL)
        out = {}
        for i, c in enumerate(classes):
            if c == NORMAL:
                continue
            w = clf.coef_[i] - clf.coef_[n]
            out[c] = [{"feature": _split(names[j])[1], "kind": _split(names[j])[0], "weight": round(float(w[j]), 4)}
                      for j in np.argsort(-w)[:k]]
        return {"method": "logreg_coef", "per_class": out}
    imp = clf.feature_importances_
    return {"method": "importance", "per_class": {"all": [
        {"feature": _split(names[j])[1], "kind": _split(names[j])[0], "weight": round(float(imp[j]), 4)}
        for j in np.argsort(-imp)[:k]]}}


def explain(model, classes, names, text: str, k=15) -> dict:
    feats, clf = model.named_steps["features"], model.named_steps["clf"]
    proba = model.predict_proba([text])
    score, kind = attack_scores(proba, classes)
    normalized = feats.named_steps["normalize"].transform([text])[0]
    out = {"normalized": normalized, "attack_score": float(score[0]), "attack_type": str(kind[0]),
           "proba": {c: round(float(p), 4) for c, p in zip(classes, proba[0])},
           "contributions": [], "char_weights": []}
    if not hasattr(clf, "coef_"):
        return out
    x = feats.transform([text]).tocsr()
    w = clf.coef_[classes.index(out["attack_type"])] - clf.coef_[classes.index(NORMAL)]
    contrib = x.data * w[x.indices]
    out["contributions"] = [{"feature": _split(names[x.indices[i]])[1], "kind": _split(names[x.indices[i]])[0],
                             "weight": round(float(contrib[i]), 4)}
                            for i in np.argsort(-np.abs(contrib))[:k]]
    # spread each n-gram's contribution over the characters it covers, for text highlighting
    cw = np.zeros(len(normalized))
    for j, c in zip(x.indices, contrib):
        kind_, gram = _split(names[j])
        if kind_ != "tfidf" or not gram:
            continue
        starts, s = [], normalized.find(gram)
        while s != -1:
            starts.append(s)
            s = normalized.find(gram, s + 1)
        for s in starts:
            cw[s:s + len(gram)] += c / len(gram) / len(starts)
    out["char_weights"] = np.round(cw, 4).tolist()
    return out
