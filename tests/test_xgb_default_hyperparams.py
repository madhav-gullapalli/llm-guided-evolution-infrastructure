import sys
from pathlib import Path

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "sota" / "Surrogate")
)

from naslib.predictors.trees.xgb import XGBoost
import model as surrogate_model


def test_xgboost_accepts_instance_default_hyperparams_before_base_init():
    class CustomXGBoost(XGBoost):
        def __init__(self):
            self.default_hyperparams = {"max_depth": 4}
            super().__init__()

    predictor = CustomXGBoost()

    assert predictor.default_hyperparams == {"max_depth": 4}
    assert predictor.set_random_hyperparams() == {"max_depth": 4}


def test_xgboost_default_hyperparams_returns_an_independent_mapping():
    predictor = XGBoost()
    defaults = predictor.default_hyperparams
    defaults["max_depth"] = 2

    assert predictor.default_hyperparams["max_depth"] == 6


def test_predictor_builder_ignores_optional_keys_missing_from_runtime_config(
    monkeypatch,
):
    kwargs = surrogate_model.PREDICTOR_KWARG_KEYS["xgboost"]
    monkeypatch.setitem(
        surrogate_model.PREDICTOR_KWARG_KEYS,
        "xgboost",
        (*kwargs, "objective", "alpha"),
    )
    config = {
        **surrogate_model.DEFAULT_SURROGATE_CONFIG,
        "corpus_path": "unused-in-this-constructor-test",
    }

    predictor_kwargs = surrogate_model.build_predictor_kwargs(config)

    assert "objective" not in predictor_kwargs
    assert "alpha" not in predictor_kwargs
