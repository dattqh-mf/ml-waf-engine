"""Hand-crafted statistics on the normalised request text."""
import math
import re
from collections import Counter

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

LEXICAL_FEATURES = ["length", "n_special", "special_ratio", "digit_ratio", "entropy",
                    "sql_hits", "xss_hits", "traversal_hits"]
SPECIAL = set("'\"<>;()=-#/*\\|&%{}[]`$")
SQL_RE = re.compile(r"\b(select|union|insert|update|delete|drop|sleep|benchmark|waitfor|"
                    r"information_schema|concat|extractvalue|updatexml|pg_sleep)\b|--|#|'\s*(or|and)\s")
XSS_RE = re.compile(r"<\s*/?\s*(script|img|svg|iframe|body|object|embed|video|audio|details|input|math|"
                    r"marquee|form|a)\b|\bon[a-z]+\s*=|javascript:|alert\(|prompt\(|confirm\(|document\.cookie")
TRAVERSAL_RE = re.compile(r"\.\.[/\\]")


def entropy(s: str) -> float:
    n = len(s)
    return -sum(c / n * math.log2(c / n) for c in Counter(s).values()) if n else 0.0


def lexical_vector(s: str) -> list[float]:
    n = max(len(s), 1)
    special = sum(c in SPECIAL for c in s)
    return [len(s), special, special / n, sum(c.isdigit() for c in s) / n, entropy(s),
            len(SQL_RE.findall(s)), len(XSS_RE.findall(s)), len(TRAVERSAL_RE.findall(s))]


class LexicalFeatures(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return np.array([lexical_vector(s) for s in X], dtype=float)

    def get_feature_names_out(self, input_features=None):
        return np.array(LEXICAL_FEATURES)
