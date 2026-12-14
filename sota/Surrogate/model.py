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


# --OPTION--
DEFAULT_SURROGATE_CONFIG = {
    "name": "xgboost",
    "embedding_col": "codebert_pytorch_code_exclude_helper_fp32_embedding",
    "feature_mode": "arch",  # "arch", "codebert" or "hybrid"
    "use_pca": False,
    "pca_components": 128,
    "ss_type": "nasbench301",
    "hparams_from_file": False,
    "nthread": 4,
    "device": "cuda",
    "tree_method": "hist",
    "max_depth": 6,
    "min_child_weight": 1,
    "colsample_bytree": 0.8,
    "colsample_bylevel": 1.0,
    "learning_rate": 0.1,
    "subsample": 0.8,
    "reg_lambda": 1.0,
    "gamma": 0.0,
    "num_boost_round": 500,
}


def get_effective_predictor_signature(cfg):
    predictor_kwargs = build_predictor_kwargs(cfg)
    predictor_cls = predictor_kwargs.pop("base_predictor_cls")
    class_sources = [
        ast.dump(
            ast.parse(inspect.getsource(cls)),
            include_attributes=False,
        )
        for cls in (predictor_cls, *predictor_cls.__bases__)
        if cls is not object
    ]
    payload = {
        "predictor_kwargs": predictor_kwargs,
        "predictor_classes": class_sources,
        "search_policy_config": get_search_policy_config(),
        "search_policy_class": ast.dump(
            ast.parse(inspect.getsource(SurrogateUsageOptimizer)),
            include_attributes=False,
        ),
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()


def get_surrogate_config(base_cfg=None, **runtime_constants):
    cfg = DEFAULT_SURROGATE_CONFIG.copy() if base_cfg is None else base_cfg.copy()
    cfg.update({key: value for key, value in runtime_constants.items() if value is not None})
    return cfg


# --OPTION--
class CustomXGBoost(XGBoost):
    def __init__(self, **kwargs):
        self.num_boost_round = int(kwargs.pop("num_boost_round", 500))
        if self.num_boost_round < 1:
            raise ValueError("num_boost_round must be at least 1")
        base_valid_args = [
            "encoding_type",
            "ss_type",
            "zc",
            "zc_only",
            "hpo_wrapper",
            "hparams_from_file",
        ]
        base_args = {k: v for k, v in kwargs.items() if k in base_valid_args}
        self.custom_hyperparams = {k: v for k, v in kwargs.items() if k not in base_valid_args}

        super().__init__(**base_args)

        if self.hyperparams is None:
            self.hyperparams = self.default_hyperparams.copy()
        self.hyperparams.update(self.custom_hyperparams)

        print(f"[CustomXGBoost] Hyperparams set: {self.hyperparams}")

    def fit(self, xtrain, ytrain, train_info=None, params=None, **kwargs):
        start = time.time()
        if self.hyperparams is None:
            self.hyperparams = self.default_hyperparams.copy()
        self.hyperparams.update(self.custom_hyperparams)

        result = super().fit(xtrain, ytrain, train_info, params, **kwargs)

        print(f"[CustomXGBoost] Training completed in {time.time() - start:.2f} seconds.")
        return result


# --OPTION--
SURROGATE_REGISTRY = {
    "xgboost": CustomXGBoost,
}


PREDICTOR_KWARG_KEYS = {
    "xgboost": (
        "ss_type",
        "hparams_from_file",
        "nthread",
        "device",
        "tree_method",
        "max_depth",
        "min_child_weight",
        "colsample_bytree",
        "colsample_bylevel",
        "learning_rate",
        "subsample",
        "reg_lambda",
        "gamma",
        "num_boost_round",
    ),
}


def build_predictor_kwargs(cfg):
    name = cfg["name"]
    if name not in SURROGATE_REGISTRY:
        raise ValueError(f"Unknown surrogate: {name}")
    if "corpus_path" not in cfg:
        raise ValueError("Missing required runtime config: corpus_path")

    predictor_kwargs = {
        "base_predictor_cls": SURROGATE_REGISTRY[name],
        "corpus_path": cfg["corpus_path"],
        "embedding_col": cfg["embedding_col"],
        "feature_mode": cfg.get("feature_mode", "arch"),
        "use_pca": cfg["use_pca"],
        "pca_components": cfg["pca_components"],
    }
    predictor_kwargs.update({
        key: cfg[key] for key in PREDICTOR_KWARG_KEYS[name] if key in cfg
    })
    return predictor_kwargs


# --OPTION--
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
