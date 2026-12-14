#!/usr/bin/env python3
"""Pick top models, and compare final_eval groups against the published table.

  nb301_report.py top <run dir> [-n 5]
  nb301_report.py compare "Seed model=seed_model" "Surrogate only=predictor_only" \
      "Coevolution=coevolution" "Random=random"
"""
import argparse
import csv
import json
import math
import pickle
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TARGET = 95.02
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
INK, MUTED = "#191919", "#666666"


def top(args):
    genes = {}
    for path in Path(args.run).glob("global_data/global_gen_*.pkl"):
        with path.open("rb") as file:
            data = pickle.load(file)
        for key in ("GLOBAL_DATA_HIST", "GLOBAL_DATA"):
            for gene, entry in data[key].items():
                fitness = entry.get("fitness")
                if fitness and all(math.isfinite(v) for v in fitness):
                    genes[gene] = fitness
    copies = {}
    for gene, fitness in genes.items():
        copies.setdefault(tuple(fitness), []).append(gene)
    for (tau, mse, gain), same in sorted(
        copies.items(), key=lambda kv: (kv[0][2], kv[0][0]), reverse=True
    )[:args.n]:
        note = f"  (+{len(same) - 1} with identical results)" if len(same) > 1 else ""
        print(f"model_{same[0]}  search_gain={gain:.3f}  tau={tau:.3f}{note}")


def load(tag, np, budget):
    runs = {}
    for path in sorted((ROOT / "final_eval" / tag).rglob("trajectory_trial_0_seed_*.json")):
        values = [row["true_accuracy"] for row in json.loads(path.read_text())]
        if len(values) < budget:
            print(f"skipping incomplete {path}")
            continue
        seed = path.stem.rsplit("_", 1)[1]
        if seed in runs:
            raise SystemExit(f"final_eval/{tag} holds more than one model; use one tag per model")
        runs[seed] = np.maximum.accumulate(values[:budget])
    if not runs:
        raise SystemExit(f"No finished runs under final_eval/{tag}")
    return np.array(list(runs.values()))


def compare(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    if len(args.groups) > len(COLORS):
        raise SystemExit(f"At most {len(COLORS)} groups")
    groups = [(label, load(tag, np, args.budget))
              for label, tag in (g.split("=", 1) for g in args.groups)]
    optimum = max(curves.max() for _, curves in groups)
    threshold = 0.99 * optimum
    x = np.arange(1, args.budget + 1)
    plt.rcParams.update({"text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.edgecolor": "#cccccc",
                         "axes.spines.top": False, "axes.spines.right": False})
    figure, (left, right) = plt.subplots(1, 2, figsize=(13, 5),
                                         gridspec_kw={"width_ratios": [3, 2]})
    rows, speeds = [], []
    for (label, curves), color in zip(groups, COLORS):
        mean, std = curves.mean(0), curves.std(0, ddof=1) if len(curves) > 1 else 0 * x
        left.plot(x, mean, color=color, lw=2, label=label)
        left.fill_between(x, mean - std, mean + std, color=color, alpha=0.15, lw=0)
        hits = [int(np.argmax(c >= threshold)) + 1 for c in curves if c[-1] >= threshold]
        speeds.append(hits)
        rows.append([label, len(curves), f"{curves[:, -1].mean():.3f}",
                     f"{curves[:, -1].std(ddof=1) if len(curves) > 1 else float('nan'):.3f}",
                     f"{curves[:, -1].max():.3f}",
                     f"{np.median(hits):.0f}" if hits else "-",
                     f"{len(hits)}/{len(curves)}",
                     "yes" if curves[:, -1].mean() > TARGET else "no"])
    left.axhline(TARGET, color=MUTED, lw=1, ls="--")
    left.annotate(f"GNE-NAS {TARGET}", (args.budget, TARGET), ha="right", va="bottom",
                  fontsize=9, color=MUTED, xytext=(0, 3), textcoords="offset points")
    left.set(xlabel="Architectures evaluated", ylabel="Best NB301 accuracy so far (%)",
             title="Best so far (mean ± std over seeds)", xlim=(1, args.budget))
    left.set_ylim(bottom=min(c[:, 9].mean() for _, c in groups) - 0.1)
    left.grid(axis="y", color="#eeeeee")
    left.set_axisbelow(True)
    left.legend(frameon=False, loc="lower right")
    for i, (hits, color) in enumerate(zip(speeds, COLORS)):
        if len(set(hits)) > 1:
            body = right.violinplot([hits], [i], showextrema=False, widths=0.7)["bodies"][0]
            body.set(facecolor=color, alpha=0.25)
        jitter = np.random.RandomState(0).uniform(-0.08, 0.08, len(hits))
        right.scatter(i + jitter, hits, color=color, s=36, edgecolor="white", zorder=3)
        right.annotate(f"{len(hits)}/{len(groups[i][1])} reached", (i, 0), ha="center",
                       fontsize=8, color=MUTED, xytext=(0, 4), textcoords="offset points")
    right.set_xticks(range(len(groups)), [label for label, _ in groups], rotation=15)
    right.set(ylabel="Evaluations", ylim=(-args.budget * 0.06, args.budget),
              title=f"Evaluations to reach {threshold:.2f}%\n(within 1% of best found, {optimum:.2f}%)")
    right.grid(axis="y", color="#eeeeee")
    right.set_axisbelow(True)
    figure.tight_layout()
    out = ROOT / "final_eval"
    figure.savefig(out / "comparison.png", dpi=180)
    header = ["group", "seeds", "mean", "std", "best", "median_evals_to_1pct",
              "reached_1pct", f"mean_beats_{TARGET}"]
    with (out / "comparison.csv").open("w", newline="") as file:
        csv.writer(file).writerows([header] + rows)
    for row in [header] + rows:
        print("  ".join(f"{str(v):>20}" for v in row))
    print(f"Saved {out}/comparison.png and comparison.csv")


parser = argparse.ArgumentParser()
commands = parser.add_subparsers(required=True)
p = commands.add_parser("top")
p.add_argument("run")
p.add_argument("-n", type=int, default=5)
p.set_defaults(run_command=top)
p = commands.add_parser("compare")
p.add_argument("groups", nargs="+")
p.add_argument("--budget", type=int, default=300)
p.set_defaults(run_command=compare)
arguments = parser.parse_args()
arguments.run_command(arguments)
