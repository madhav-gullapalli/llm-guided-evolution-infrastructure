"""Noise-free NAS-Bench-301 (xgb_v1.0) scoring for any DARTS architecture.

Needs the models converted by sota/Surrogate/nb301_convert.py, because the
released pickles cannot be read by xgboost >= 3.1.
"""
import os
from pathlib import Path

import numpy as np


def scoring_mode():
    mode = os.getenv("NB301_SCORING", "ensemble").lower()
    if mode not in ("ensemble", "table"):
        raise ValueError("NB301_SCORING must be 'ensemble' or 'table'")
    return mode


def _load_config_loader(config_path):
    """Build NB301's ConfigLoader despite constructor bugs in ConfigSpace 0.4.x.

    NormalFloatHyperparameter rejects float defaults, and integer
    hyperparameters reject a missing default. Only training settings (learning
    rate, weight decay, layers, ...) are affected; they are the same for every
    architecture and the xgb_v1.0 trees never split on them.
    """
    from types import SimpleNamespace

    import ConfigSpace.hyperparameters as csh
    import ConfigSpace.read_and_write.json as cs_json
    import nasbench301.surrogate_models.utils as nb_utils

    def normal_float(name, log, mu, sigma, default_value):
        return csh.UniformFloatHyperparameter(
            name, lower=mu / 10, upper=mu * 10, log=log,
            default_value=default_value)

    patched = SimpleNamespace(
        UniformIntegerHyperparameter=lambda name, lower, upper:
            csh.UniformIntegerHyperparameter(
                name, lower=lower, upper=upper, default_value=lower),
        UniformFloatHyperparameter=lambda name, lower, upper:
            csh.UniformFloatHyperparameter(
                name, lower=float(lower), upper=float(upper),
                default_value=float(lower)),
    )
    saved = cs_json.NormalFloatHyperparameter, nb_utils.CSH
    cs_json.NormalFloatHyperparameter, nb_utils.CSH = normal_float, patched
    try:
        return nb_utils.ConfigLoader(str(config_path))
    finally:
        cs_json.NormalFloatHyperparameter, nb_utils.CSH = saved


class NB301Scorer:
    def __init__(self, model_dir):
        model_dir = Path(model_dir)
        paths = sorted(model_dir.glob("member_*.ubj"))
        if len(paths) != 10:
            raise FileNotFoundError(
                f"Expected 10 converted NB301 models in {model_dir}, found "
                f"{len(paths)}. Run sota/Surrogate/nb301_convert.py first."
            )
        import xgboost as xgb
        import nasbench301
        from nasbench301.api import fixed_hyperparameters

        config_path = Path(nasbench301.__file__).parent / "configspace.json"
        self._xgb = xgb
        self._fixed = dict(fixed_hyperparameters)
        self._loader = _load_config_loader(config_path)
        threads = int(os.getenv("SLURM_CPUS_PER_TASK", "4"))
        self._boosters = []
        for path in paths:
            booster = xgb.Booster(model_file=str(path))
            booster.set_param({"nthread": threads, "device": "cpu"})
            self._boosters.append(booster)
        self._cache = {}

    def features(self, compact):
        from naslib.search_spaces.nasbench301.conversions import (
            convert_compact_to_config,
        )

        config = {**self._fixed, **convert_compact_to_config(compact)}
        vector = np.array(
            self._loader.query_config_dict(config).get_array(), dtype=float
        )
        vector[np.isnan(vector)] = -1
        return vector

    def predict_many(self, compacts):
        compacts = list(compacts)
        missing = list(dict.fromkeys(c for c in compacts if c not in self._cache))
        if missing:
            data = self._xgb.DMatrix(np.vstack([self.features(c) for c in missing]))
            scores = np.mean([b.predict(data) for b in self._boosters], axis=0)
            self._cache.update(zip(missing, map(float, scores)))
        return [self._cache[c] for c in compacts]

    def __call__(self, compact):
        return self.predict_many([compact])[0]
