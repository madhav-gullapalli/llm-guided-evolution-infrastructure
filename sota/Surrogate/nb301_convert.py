#!/usr/bin/env python3
"""Convert the released NB301 xgb_v1.0 pickles to .ubj.

Must run under an OLD xgboost (1.7.6), not the project environment:
  uv run --no-project --python 3.10 --with xgboost==1.7.6 --with "numpy<2" \
      --with "scipy<1.14" python sota/Surrogate/nb301_convert.py
The pickles are the official NB301 release; only run this on trusted files.
"""
import os
import pickle
from pathlib import Path

import numpy as np
import xgboost as xgb

DATA = Path(__file__).resolve().parent / "naslib" / "data"
SOURCE = DATA / "nb_models_1.0" / "xgb_v1.0"
# Outside naslib/data, which is a link to the original checkout.
TARGET = Path(__file__).resolve().parent / "nb301_converted"


def main():
    TARGET.mkdir(exist_ok=True)
    models = sorted(SOURCE.glob("*/xgb/*/surrogate_model.model"),
                    key=lambda p: int(p.parts[-4]))
    if len(models) != 10:
        raise SystemExit(f"Expected 10 models under {SOURCE}, found {len(models)}")
    probe, predictions = None, []
    for index, path in enumerate(models):
        with path.open("rb") as file:
            booster = pickle.load(file)
        if probe is None:
            columns = booster.num_features()
            probe = np.random.RandomState(0).randint(
                -1, 7, size=(64, columns)).astype(float)
        predictions.append(booster.predict(xgb.DMatrix(probe)))
        temporary = TARGET / f"tmp_{index}.ubj"
        booster.save_model(str(temporary))
        os.replace(temporary, TARGET / f"member_{index}.ubj")
        print(f"converted {index + 1}/10", flush=True)
    np.savez(TARGET / "probe.npz", x=probe, y=np.array(predictions))
    print(f"Done: {TARGET}")


if __name__ == "__main__":
    main()
