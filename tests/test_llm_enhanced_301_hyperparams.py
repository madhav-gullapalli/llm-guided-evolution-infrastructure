import pytest

from naslib.predictors.llm_enhanced_301 import LLM_NB301_Predictor


class _PredictorWithHyperparams:
    def __init__(self):
        self.hyperparams = {"early_stopping_rounds": 10, "max_depth": 4}
        self.custom_hyperparams = {"learning_rate": 0.05}

    def set_hyperparams(self, params):
        self.hyperparams = dict(params)


def test_ensemble_hyperparams_preserve_predictor_specific_settings():
    wrapper = LLM_NB301_Predictor.__new__(LLM_NB301_Predictor)
    wrapper.predictor = _PredictorWithHyperparams()

    wrapper.set_hyperparams({"max_depth": 6})

    assert wrapper.predictor.hyperparams == {
        "max_depth": 6,
        "early_stopping_rounds": 10,
        "learning_rate": 0.05,
    }


def test_set_hyperparams_rejects_non_naslib_predictor():
    wrapper = LLM_NB301_Predictor.__new__(LLM_NB301_Predictor)
    wrapper.predictor = object()

    with pytest.raises(TypeError, match="must implement set_hyperparams"):
        wrapper.set_hyperparams({})
