"""Raw request text -> feature matrix, as ONE sklearn object.

Normalisation lives inside the pipeline, so the exported model applies exactly the same
preprocessing at serving time as in training (no train/serve skew).
"""
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer, MaxAbsScaler

from src.data.cleaner import norm
from src.features.lexical_features import LexicalFeatures
from src.features.vectorizer import build_tfidf


def normalize_batch(X):
    return [norm(x) for x in X]


def build_feature_pipeline(cfg: dict) -> Pipeline:
    parts = [("tfidf", build_tfidf(cfg["tfidf"]))]
    if cfg["lexical"]["enabled"]:
        parts.append(("lexical", Pipeline([("stats", LexicalFeatures()), ("scale", MaxAbsScaler())])))
    return Pipeline([("normalize", FunctionTransformer(normalize_batch)), ("union", FeatureUnion(parts))])
