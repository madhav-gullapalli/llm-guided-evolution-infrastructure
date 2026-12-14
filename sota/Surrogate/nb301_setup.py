#!/usr/bin/env python3
"""Verify the converted NB301 ensemble and build the matching fixed holdout.

Run from the repository root with the project Python, after nb301_convert.py.
"""
import os
import pickle
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.argv = sys.argv[:1]
sys.path.insert(0, str(HERE))

import numpy as np
import xgboost as xgb
from scipy.stats import kendalltau

from naslib import utils  # noqa: F401  (same import order as eval.py)
import naslib.search_spaces  # noqa: F401
from naslib.utils.nb301_scorer import NB301Scorer

TARGET = HERE / "nb301_converted"


def main():
    probe = np.load(TARGET / "probe.npz")
    for index, expected in enumerate(probe["y"]):
        booster = xgb.Booster(model_file=str(TARGET / f"member_{index}.ubj"))
        actual = booster.predict(xgb.DMatrix(probe["x"]))
        if not np.allclose(actual, expected, atol=1e-3):
            raise SystemExit(f"FAIL: member {index} predicts differently after conversion")
    print("PASS: conversion preserved predictions")

    scorer = NB301Scorer(TARGET)
    with open(HERE / "naslib/data/nb301_full_training.pickle", "rb") as file:
        table = pickle.load(file)
    archs = list(table)
    truth = np.array([table[a]["val_accuracies"][-1] for a in archs])
    scores = np.array(scorer.predict_many(archs))
    mae, tau = np.mean(abs(truth - scores)), kendalltau(truth, scores)[0]
    print(f"table vs ensemble: MAE={mae:.3f} tau={tau:.3f}; "
          f"max table={truth.max():.3f} max ensemble={scores.max():.3f}")
    # A wrong feature order shows up here as a large error.
    if mae > 0.6 or tau < 0.7:
        raise SystemExit("FAIL: ensemble disagrees with the trained table; do not run.")

    with open(ROOT / "fixed_test_set_nasbench301_cifar10.pkl", "rb") as file:
        compacts, _ = pickle.load(file)
    out = ROOT / "fixed_test_set_nasbench301_cifar10_ensemble.pkl"
    temporary = out.with_suffix(".tmp")
    with temporary.open("wb") as file:
        pickle.dump((compacts, scorer.predict_many(compacts)), file)
    os.replace(temporary, out)
    print(f"PASS: wrote {out}")


if __name__ == "__main__":
    main()
