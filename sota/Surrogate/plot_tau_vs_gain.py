#!/usr/bin/env python3
"""Scatter each model's Kendall tau against its search gain.

  python sota/Surrogate/plot_tau_vs_gain.py titanic_islands_run_7687883 [--last 10]
"""
import argparse
import math
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BASE_TAU, BASE_GAIN = 0.415, 0.836
WINNER = "xXx49Sy5Jn4sPw8F9F79BlBkOoD"
INK, MUTED, BLUE, ORANGE, GREEN = "#191919", "#666666", "#257de0", "#f47230", "#1e9e6a"

parser = argparse.ArgumentParser()
parser.add_argument("run")
parser.add_argument("--last", type=int, default=10)
args = parser.parse_args()
data = pickle.loads((Path(args.run) / "global_data" / f"global_gen_{args.last}.pkl").read_bytes())
models = {}
for key in ("GLOBAL_DATA_HIST", "GLOBAL_DATA"):
    for gene, entry in data[key].items():
        fitness = entry.get("fitness")
        if fitness and all(map(math.isfinite, fitness)):
            models[gene] = fitness
tau, gain = np.array([(f[0], f[2]) for f in models.values()]).T
shown = (tau > 0.3) & (gain > 0.3)
r = np.corrcoef(tau[shown], gain[shown])[0, 1]

plt.rcParams.update({"font.size": 12, "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": "#cccccc",
                     "axes.spines.top": False, "axes.spines.right": False})
figure, axis = plt.subplots(figsize=(11, 6.5), layout="constrained")
axis.scatter(tau[shown], gain[shown], s=30, color=BLUE, alpha=0.45, linewidths=0)
axis.axvline(BASE_TAU, color=ORANGE, lw=1.5, ls="--")
axis.axhline(BASE_GAIN, color=ORANGE, lw=1.5, ls="--")
axis.scatter([BASE_TAU], [BASE_GAIN], s=110, color=ORANGE, zorder=4, edgecolors="white")
axis.annotate("Original model", (BASE_TAU, BASE_GAIN), xytext=(10, -16),
              textcoords="offset points", color=ORANGE, fontweight="bold")
best_tau = max(models, key=lambda g: models[g][0])
for gene, color, text, offset in ((WINNER, GREEN, "Best search (winner)", (14, -12)),
                                  (best_tau, BLUE, "Best tau", (-10, 75))):
    t, _, g = models[gene]
    axis.scatter([t], [g], s=110, color=color, zorder=5, edgecolors="white")
    axis.annotate(f"{text}\ntau {t:.2f}, gain {g:.3f}", (t, g), xytext=offset,
                  textcoords="offset points", color=color, fontweight="bold",
                  ha="left" if offset[0] > 0 else "right",
                  bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 2})
axis.set(xlabel="Kendall tau: how well the surrogate ranks architectures",
         ylabel="Search gain (accuracy points)")
axis.set_title(f"Better ranking did not mean better search ({shown.sum()} models, "
               f"correlation {r:+.2f})", pad=12)
axis.grid(color="#eeeeee")
axis.set_axisbelow(True)
out = ROOT / "final_eval" / "tau_vs_gain.png"
figure.savefig(out, dpi=180)
print("Saved", out, "hidden", (~shown).sum())
