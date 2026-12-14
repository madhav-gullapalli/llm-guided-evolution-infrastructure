#!/usr/bin/env python3
"""Plot search gain over generations for one evolution run.

  python sota/Surrogate/plot_generations.py titanic_islands_run_7687883 [--last 10]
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
BASELINES = {"gain": 0.836, "tau": 0.415}  # original model, same 3 seeds, scored on CPU
INK, MUTED, BLUE, ORANGE = "#191919", "#666666", "#257de0", "#f47230"

parser = argparse.ArgumentParser()
parser.add_argument("run")
parser.add_argument("--last", type=int, default=None, help="last generation to show")
parser.add_argument("--metric", choices=["gain", "tau"], default="gain")
args = parser.parse_args()
BASELINE = BASELINES[args.metric]
COLUMN = 2 if args.metric == "gain" else 0
NAME = "search gain" if args.metric == "gain" else "Kendall tau"

files = sorted(Path(args.run).glob("global_data/global_gen_*.pkl"),
               key=lambda p: int(p.stem.rsplit("_", 1)[1]))
seen, points = set(), []  # (generation, search gain) for each new model
for path in files:
    generation = int(path.stem.rsplit("_", 1)[1])
    if args.last and generation > args.last:
        break
    data = pickle.loads(path.read_bytes())
    for key in ("GLOBAL_DATA_HIST", "GLOBAL_DATA"):
        for gene, entry in data[key].items():
            fitness = entry.get("fitness")
            if gene in seen or not fitness or not all(map(math.isfinite, fitness)):
                continue
            seen.add(gene)
            points.append((generation, fitness[COLUMN]))

points = np.array(points)
generations = np.arange(1, int(points[:, 0].max()) + 1)
best = np.maximum.accumulate([points[points[:, 0] == g, 1].max(initial=-np.inf)
                              for g in generations])

plt.rcParams.update({"font.size": 12, "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": "#cccccc",
                     "axes.spines.top": False, "axes.spines.right": False})
figure, axis = plt.subplots(figsize=(11, 6), layout="constrained")
jitter = np.random.default_rng(0).uniform(-0.18, 0.18, len(points))
axis.scatter(points[:, 0] + jitter, points[:, 1], s=22, color=BLUE, alpha=0.35,
             linewidths=0, label="Each new model")
axis.step(generations, best, where="post", color=BLUE, lw=2.5, label="Best so far")
axis.plot(generations, best, "o", color=BLUE, ms=6)
axis.axhline(BASELINE, color=ORANGE, lw=1.8, ls="--")
axis.annotate(f"Original model {BASELINE:.3f}", (generations[-1] + 0.4, BASELINE),
              ha="right", va="top", color=ORANGE, xytext=(0, -5), textcoords="offset points")
axis.annotate(f"{best[-1]:.3f}", (generations[-1], best[-1]), color=BLUE, fontweight="bold",
              xytext=(8, 4), textcoords="offset points")
low = np.percentile(points[:, 1], 5)
axis.set_title(f"Co-evolution: best {NAME} by generation ({len(points)} models)", pad=34)
axis.set(xlabel="Generation", ylabel=("Search gain (accuracy points" if args.metric == "gain" else "Kendall tau (ranking quality") + ", average of 3 seeds)",
         xticks=generations, xlim=(0.5, generations[-1] + 0.9),
         ylim=(min(low, BASELINE) - 0.05, best.max() + 0.05))
axis.grid(axis="y", color="#eeeeee")
axis.set_axisbelow(True)
axis.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
hidden = int((points[:, 1] < axis.get_ylim()[0]).sum())
if hidden:
    axis.text(0.01, 0.01, f"{hidden} low-scoring models below the chart are not shown",
              transform=axis.transAxes, fontsize=10, color=MUTED)
out = ROOT / "final_eval" / ("generations.png" if args.metric == "gain" else "generations_tau.png")
figure.savefig(out, dpi=180)
print("best by generation:", np.round(best, 3).tolist())
print("Saved", out)
