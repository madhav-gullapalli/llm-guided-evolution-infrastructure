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
from nb301_fixed_policy import (
    SEARCH_POLICY_CONFIG, SurrogateUsageOptimizer, get_search_policy_config,
)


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
