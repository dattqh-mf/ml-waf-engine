"""Features must be identical at training and serving time."""
import numpy as np

from src.data.parser import request_to_text
from src.features.behavior_features import bf_features
from src.features.lexical_features import LEXICAL_FEATURES, lexical_vector
from src.serving.schema import InspectRequest


def test_lexical_vector():
    v = dict(zip(LEXICAL_FEATURES, lexical_vector("1' union select password from users-- -")))
    assert v["sql_hits"] >= 3 and v["xss_hits"] == 0
    v = dict(zip(LEXICAL_FEATURES, lexical_vector("<img src=x onerror=alert(1)>")))
    assert v["xss_hits"] >= 2 and v["sql_hits"] == 0
    assert dict(zip(LEXICAL_FEATURES, lexical_vector("../../etc/passwd")))["traversal_hits"] == 2
    assert lexical_vector("") == [0, 0, 0, 0, 0, 0, 0, 0]


def test_bf_features():
    ev = [[i * 0.5, True, True, "admin"] for i in range(10)] + [[1, False, False, ""]]
    assert bf_features(ev) == [11, 10, 1.0, 1, 0.5, 0.0]
    assert bf_features([]) == [0, 0, 0.0, 0, 60, 60]


def test_serving_uses_same_text_and_model_as_training(predictor):
    req = InspectRequest(ip="1.1.1.1", path="/item", query="id=1%27+or+1%3D1--", body="a=b")
    b = predictor.payload
    text = request_to_text(req.path, req.query, req.body, b["max_text_len"])
    expected = 1 - b["model"].predict_proba([text])[0][b["classes"].index("normal")]
    assert np.isclose(predictor.payload_score(req)[1], expected)


def test_normalisation_is_inside_the_model(predictor):
    m = predictor.payload["model"]
    plain = "/item?id=1' union select password from users-- -"
    encoded = "/item?id=1%2527%2520UnIoN%2520SeLeCt%2520password%2520from%2520users--%2520-"
    assert np.allclose(m.predict_proba([plain]), m.predict_proba([encoded]))
