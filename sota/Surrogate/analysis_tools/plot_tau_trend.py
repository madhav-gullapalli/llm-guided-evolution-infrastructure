#!/usr/bin/env python3
"""Plot surrogate Kendall tau trends for an LLM-GE run.

For NB201, reads <run>/analysis/summary.csv and plots overall/top-10% tau plus the
parameter-count baseline by generation. For NB301, loads saved run artifacts directly and plots
overall held-out tau by ancestry mutation depth.

Example (from repo root):
  uv run python sota/Surrogate/analysis_tools/plot_tau_trend.py --run titanic_islands_run --search-space nasbench301
Writes ``Run visualization/<run>_tau_trend.png`` by default.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import pickle
from collections import defaultdict
from pathlib import Path

import matplotlib
from scipy.stats import kendalltau

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
SURROGATE_DIR = Path(__file__).resolve().parents[1]

SERIES = [
    ("kendall_tau", "param_count_tau", "Kendall τ (all test architectures)", "tab:blue"),
    ("top10_tau", "param_count_top10_tau", "Top-10% τ (best architectures only)", "tab:orange"),
]


def load_nb301_rows(
    run_dir: Path, run_root: Path, results_dir: Path, dataset: str, seed: int
) -> list[dict]:
    ancestry = {}
    for path in sorted((run_dir / "global_data").glob("global_gen_*.pkl")):
        with path.open("rb") as file:
            data = pickle.load(file)
        ancestry.update(data.get("GLOBAL_DATA_ANCESTRY", {}))
    mutations = {
        gene: entry.get("MUTATE_TYPE", ["unknown"])[-1]
        for gene, entry in ancestry.items()
        if gene != "model"
    }
    mutation_depths = {
        gene: max(0, len(entry.get("MUTATE_TYPE", [])) - 1)
        for gene, entry in ancestry.items()
        if gene != "model"
    }

    rows_by_gene = {}
    pattern = f"*/nasbench301/{dataset}/**/surrogate_metrics_trial_*_seed_{seed}.json"
    for path in run_root.glob(pattern):
        data = json.loads(path.read_text())
        gene = path.relative_to(run_root).parts[0]
        tau_values = data.get("kendall_tau", [])
        result_path = results_dir / f"{gene}_results.txt"
        test_predictions = data.get("test_predictions") or {}
        if test_predictions.get("kendall_tau") is not None:
            tau = float(test_predictions["kendall_tau"])
        elif result_path.is_file():
            fields = result_path.read_text().strip().split(",")
            try:
                tau = float(fields[0])
            except (IndexError, ValueError) as error:
                raise ValueError(f"Invalid NB301 result file: {result_path}") from error
        elif tau_values:
            tau = float(tau_values[-1]) if tau_values[-1] is not None else math.nan
        else:
            continue
        if not math.isfinite(tau):
            tau = next(
                (
                    float(value)
                    for value in reversed(tau_values)
                    if value is not None and math.isfinite(float(value))
                ),
                math.nan,
            )
        if not math.isfinite(tau):
            continue

        true_accuracy = np.asarray(
            test_predictions.get("true_accuracy", []), dtype=float
        )
        predicted_accuracy = np.asarray(
            test_predictions.get("predicted_accuracy", []), dtype=float
        )
        top10_tau = None
        if (
            true_accuracy.size >= 2
            and true_accuracy.size == predicted_accuracy.size
        ):
            top_count = max(2, math.ceil(true_accuracy.size * 0.1))
            top_indices = np.argsort(true_accuracy)[-top_count:]
            value = kendalltau(
                true_accuracy[top_indices], predicted_accuracy[top_indices]
            )[0]
            if np.isfinite(value):
                top10_tau = float(value)

        trajectory_paths = sorted(
            (run_root / gene).glob(
                f"nasbench301/{dataset}/**/trajectory_trial_*_seed_{seed}.json"
            ),
            key=lambda trajectory: trajectory.stat().st_mtime,
        )
        accuracies = []
        if trajectory_paths:
            trajectory = json.loads(trajectory_paths[-1].read_text())
            accuracies = [
                float(item["true_accuracy"])
                for item in trajectory
                if item.get("true_accuracy") is not None
                and math.isfinite(float(item["true_accuracy"]))
            ]
        rows_by_gene[gene] = {
            "gene": gene,
            "status": "ok",
            "generation": mutation_depths.get(gene),
            "kendall_tau": tau,
            "top10_tau": top10_tau,
            "guided_best_acc": max(accuracies) if accuracies else None,
            "guided_mean_acc": sum(accuracies) / len(accuracies) if accuracies else None,
            "island": "unknown",
            "mode": data.get("model_features", {}).get(
                "search_policy_class", data.get("predictor_class", "NB301")
            ),
            "mutation": mutations.get(gene, "unknown"),
        }
    return list(rows_by_gene.values())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True, help="Run folder, e.g. surrogate_islands_run")
    parser.add_argument("--search-space", choices=["nasbench201", "nasbench301"], default="nasbench201")
    parser.add_argument("--run-root", type=Path, default=None, help="Per-gene run root")
    parser.add_argument("--results-dir", type=Path, default=None, help="Per-gene fitness results")
    parser.add_argument("--dataset", default=None)
    parser.add_argument("--seed", type=int, default=242)
    parser.add_argument("--summary", type=Path, default=None, help="Default: <run>/analysis/summary.csv")
    parser.add_argument("--output", type=Path, default=None, help="Default: <run>/analysis/tau_trend.png")
    args = parser.parse_args()

    run_dir = args.run if args.run.is_absolute() or args.run.exists() else REPO_ROOT / args.run
    if args.search_space == "nasbench301":
        rows = load_nb301_rows(
            run_dir,
            args.run_root or SURROGATE_DIR / "run_nb301",
            args.results_dir or SURROGATE_DIR / "results",
            args.dataset or "cifar10",
            args.seed,
        )
        rows = [row for row in rows if row["generation"] is not None]
        series = [
            ("kendall_tau", None, "Kendall τ (all held-out architectures)", "tab:blue"),
            ("top10_tau", None, "Kendall τ (top 10% by true accuracy)", "tab:orange"),
        ]
    else:
        summary = args.summary or run_dir / "analysis" / "summary.csv"
        if not summary.exists():
            raise SystemExit(f"{summary} not found; run summarize_run.py --run {args.run} first")
        with open(summary, newline="") as f:
            rows = [
                r for r in csv.DictReader(f)
                if r["status"] == "ok" and r.get("top10_tau") and r["generation"]
            ]
        series = SERIES
    if not rows:
        raise SystemExit(f"No successful gene metrics found for {run_dir}")

    by_gen: dict[int, list[dict]] = defaultdict(list)
    for r in rows:
        by_gen[int(r["generation"])].append(r)
    gens = sorted(by_gen)

    fig, ax = plt.subplots(figsize=(10, 5.5))
    for col, base_col, label, color in series:
        metric_by_gen: dict[int, list[float]] = defaultdict(list)
        for row in rows:
            value = row.get(col)
            if value is not None and math.isfinite(float(value)):
                metric_by_gen[int(row["generation"])].append(float(value))
        metric_gens = sorted(metric_by_gen)
        if not metric_gens:
            continue
        values = [metric_by_gen[g] for g in metric_gens]
        ax.plot(metric_gens, [max(v) for v in values], "-o", color=color, label=f"{label}: best")
        ax.plot(metric_gens, [float(np.median(v)) for v in values], ":s", color=color, alpha=0.7, label=f"{label}: median")
        if base_col is not None:
            baselines = {r[base_col] for r in rows if r[base_col]}
            if len(baselines) == 1:
                ax.axhline(float(baselines.pop()), color=color, linestyle="--", linewidth=1,
                           label=f"{label}: parameter-count baseline")

    for g in gens:
        ax.annotate(f"n={len(by_gen[g])}", (g, 0), textcoords="offset points", xytext=(0, 4),
                    ha="center", fontsize=8, color="gray", xycoords=("data", "axes fraction"))
    ax.set_xticks(gens)
    ax.set_xlabel(
        "LLM-GE ancestry mutation depth (NB301)"
        if args.search_space == "nasbench301"
        else "LLM-GE generation (genes created in that generation)"
    )
    ax.set_ylabel("Kendall τ on held-out test architectures")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.01, 0.5))
    title = (
        "Surrogate ranking quality by mutation depth"
        if args.search_space == "nasbench301"
        else "Surrogate ranking quality by generation"
    )
    ax.set_title(f"{title} — {run_dir.name}")
    if args.search_space == "nasbench301" and not any(
        row.get("top10_tau") is not None for row in rows
    ):
        ax.text(
            0.02,
            0.97,
            "Top-10% held-out τ unavailable for these historical runs.",
            transform=ax.transAxes,
            fontsize=8,
            color="dimgray",
            va="top",
        )
    fig.tight_layout()

    output = args.output or REPO_ROOT / "Run visualization" / f"{run_dir.name}_tau_trend.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Plot saved to {output}")


if __name__ == "__main__":
    main()
