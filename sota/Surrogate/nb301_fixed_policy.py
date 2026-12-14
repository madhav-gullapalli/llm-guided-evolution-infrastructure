"""Fixed search policy for predictor-only evolution (generated from model.py)."""
import ast
import hashlib
import inspect
import json
import time

import numpy as np
from scipy.stats import norm

from naslib.optimizers.discrete.bananas.optimizer import Bananas
from naslib.predictors.ensemble import Ensemble
from naslib.predictors.trees.xgb import XGBoost

SEARCH_POLICY_CONFIG = {
    "acquisition": "ucb",
    "exploration_weight": 0.5,
    "ei_temperature": 5.0,
    "num_candidates": 200,
    "num_arches_to_mutate": 10,
    "max_mutations": 2,
}


def get_search_policy_config():
    return dict(SEARCH_POLICY_CONFIG)


class SurrogateUsageOptimizer(Bananas):
    """BANANAS policy hooks evolved alongside the surrogate predictor."""

    def __init__(self, config, zc_api=None, predictor_cls=None, predictor_kwargs=None):
        super().__init__(config, zc_api=zc_api)
        if predictor_cls is None:
            raise ValueError("An evolved predictor class is required.")
        self.predictor_cls = predictor_cls
        self.predictor_kwargs = predictor_kwargs or {}
        self.search_policy_config = get_search_policy_config()
        for key in ("num_candidates", "num_arches_to_mutate", "max_mutations"):
            if key in self.search_policy_config:
                setattr(self, key, int(self.search_policy_config[key]))

    def _get_ensemble(self):
        ensemble = Ensemble(
            num_ensemble=self.num_ensemble,
            ss_type=self.ss_type,
            predictor_type=self.predictor_type,
            zc=self.zc,
            zc_only=self.zc_only,
            config=self.config,
        )
        ensemble.ensemble = [
            self.predictor_cls(**self.predictor_kwargs)
            for _ in range(self.num_ensemble)
        ]
        return ensemble

    def _get_search_acquisition(self, ytrain):
        policy = self.search_policy_config
        acquisition = policy["acquisition"]
        exploration_weight = float(policy["exploration_weight"])
        ei_temperature = float(policy["ei_temperature"])
        if exploration_weight < 0 or ei_temperature <= 0:
            raise ValueError("Invalid acquisition-policy hyperparameters.")

        def score(architectures, info=None):
            predictions = np.asarray(self.ensemble.query(architectures, info))
            if predictions.ndim == 1:
                mean = predictions
                std = np.zeros_like(mean)
            else:
                mean = np.mean(predictions, axis=0)
                std = np.std(predictions, axis=0)

            if acquisition == "ucb":
                return mean + exploration_weight * std
            if acquisition == "ei":
                scale = np.maximum(std / ei_temperature, 1e-12)
                z = (mean - float(np.max(ytrain))) / scale
                return scale * (z * norm.cdf(z) + norm.pdf(z))
            if acquisition == "its":
                return np.random.normal(mean, std)
            if acquisition == "mean":
                return mean
            raise ValueError(f"Unsupported evolved acquisition method: {acquisition}")

        return score

    def _get_best_candidates(self, candidates, acquisition_fn):
        self._ensure_labeled_candidates(candidates)
        candidates = self._filter_test_candidates(candidates)
        if not candidates:
            raise RuntimeError("The search policy produced no eligible candidates.")
        architectures = [candidate.arch for candidate in candidates]
        info = (
            [{"zero_cost_scores": candidate.zc_scores} for candidate in candidates]
            if self.zc and len(self.train_data) <= self.max_zerocost
            else None
        )
        scores = np.asarray(acquisition_fn(architectures, info)).reshape(-1)
        if scores.size != len(candidates) or not np.all(np.isfinite(scores)):
            raise ValueError("The evolved acquisition policy returned invalid scores.")
        selected_count = min(self.k, len(candidates))
        indices = np.argsort(scores)[-selected_count:]
        return [candidates[int(index)] for index in indices]
