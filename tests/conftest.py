import pytest

from src.config import ROOT, load_config


@pytest.fixture(scope="session")
def predictor():
    cfg = load_config("model_config")["serving"]
    if not (ROOT / cfg["payload_model"]).exists() or not (ROOT / cfg["bruteforce_model"]).exists():
        pytest.skip("models not trained yet: run `make data train`")
    from src.serving.predictor import Predictor
    return Predictor(cfg)
