#!/usr/bin/env python3
"""Compare predictor-only NB301 evolution with predictor/search co-evolution."""

from __future__ import annotations

import argparse
import csv
import json
import math
import pickle
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import kendalltau


REPO_ROOT = Path(__file__).resolve().parents[3]
SURROGATE_DIR = Path(__file__).resolve().parents[1]


def _generation_from_path(path: Path) -> int:
    try:
        return int(path.stem.rsplit("_", 1)[1])
    except (IndexError, ValueError):
        return -1


def _run_gene_generations(run_dir: Path) -> dict[str, int]:
    first_generation: dict[str, int] = {}
    created_genes = set()
    global_dir = run_dir / "global_data"
    for path in sorted(
        global_dir.glob("global_gen_*.pkl"), key=_generation_from_path
    ):
        generation = _generation_from_path(path)
        with path.open("rb") as file:
            data = pickle.load(file)
        for key in ("GLOBAL_DATA_HIST", "GLOBAL_DATA", "GLOBAL_DATA_ANCESTRY"):
            for gene in data.get(key, {}):
                if gene != "model":
                    first_generation.setdefault(gene, generation)
        for gene, entry in data.get("GLOBAL_DATA_ANCESTRY", {}).items():
            if entry.get("MUTATE_TYPE", [None])[-1] == "CREATED":
                created_genes.add(gene)
    for gene in created_genes:
        first_generation[gene] = 0
    first_generation.pop("model", None)
    return first_generation


def _finite_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _top10_tau(predictions: dict[str, Any]) -> float | None:
    true = np.asarray(predictions.get("true_accuracy", []), dtype=float)
    predicted = np.asarray(predictions.get("predicted_accuracy", []), dtype=float)
    if true.size < 2 or true.size != predicted.size:
        return None
    count = max(2, math.ceil(true.size * 0.1))
    top = np.argsort(true)[-count:]
    return _finite_float(kendalltau(true[top], predicted[top])[0])


def _load_run_rows(
    run_dir: Path,
    run_root: Path,
    results_dir: Path,
    dataset: str,
    seed: int,
    label: str,
) -> list[dict[str, Any]]:
    if not (run_dir / "global_data").is_dir():
        raise FileNotFoundError(f"No global_data/ found under {run_dir}")
    generations = _run_gene_generations(run_dir)
    rows = []
    for gene, generation in sorted(generations.items()):
        pattern = (
            f"nasbench301/{dataset}/**/"
            f"surrogate_metrics_trial_*_seed_{seed}.json"
        )
        metric_paths = sorted(
            (run_root / gene).glob(pattern),
            key=lambda path: path.stat().st_mtime,
        )
        if not metric_paths:
            continue
        metric_path = metric_paths[-1]
        metrics = json.loads(metric_path.read_text())
        report_predictions = metrics.get("test_predictions") or {}
        validation_predictions = metrics.get("validation_predictions") or {}

        tau = _finite_float(report_predictions.get("kendall_tau"))
        tau_source = "independent report holdout"
        if tau is None:
            values = metrics.get("kendall_tau", [])
            tau = _finite_float(values[-1]) if values else None
            tau_source = "last recorded evaluator τ"
        if tau is None:
            result_path = results_dir / f"{gene}_results.txt"
            if result_path.is_file():
                tau = _finite_float(result_path.read_text().strip().split(",")[0])
                tau_source = "fitness result"
        if tau is None:
            continue

        top10_tau = _top10_tau(report_predictions)
        top10_source = "independent report holdout"
        if top10_tau is None:
            top10_tau = _top10_tau(validation_predictions)
            top10_source = "validation holdout"

        rows.append({
            "mode": label,
            "gene": gene,
            "generation": generation,
            "kendall_tau": tau,
            "top10_tau": top10_tau,
            "tau_source": tau_source,
            "top10_source": top10_source if top10_tau is not None else "",
        })
    return rows


def _summarize_by_generation(
    rows: list[dict[str, Any]], metric: str
) -> dict[int, tuple[int, float, float]]:
    grouped: dict[int, list[float]] = defaultdict(list)
    for row in rows:
        value = _finite_float(row.get(metric))
        generation = row.get("generation")
        if value is not None and generation is not None:
            grouped[int(generation)].append(value)
    return {
        generation: (len(values), max(values), statistics.median(values))
        for generation, values in grouped.items()
    }


def _draw_metric_panel(
    ax,
    rows_by_mode: list[list[dict[str, Any]]],
    labels: list[str],
    colors: list[str],
    metric: str,
    ylabel: str,
) -> None:
    summaries = [
        _summarize_by_generation(rows, metric) for rows in rows_by_mode
    ]
    generations = sorted({
        generation
        for summary in summaries
        for generation in summary
    })
    if not generations:
        ax.text(
            0.5, 0.5, "No compatible metrics saved",
            ha="center", va="center", transform=ax.transAxes,
        )
        ax.set_ylabel(ylabel)
        return

    for label, color, summary in zip(labels, colors, summaries):
        plot_generations = sorted(summary)
        best = [summary[generation][1] for generation in plot_generations]
        median = [summary[generation][2] for generation in plot_generations]
        ax.plot(
            plot_generations, best, "-o", color=color,
            label=f"{label}: best",
        )
        ax.plot(
            plot_generations, median, ":s", color=color, alpha=0.75,
            label=f"{label}: median",
        )

    for generation in generations:
        counts = [
            summary.get(generation, (0, 0.0, 0.0))[0]
            for summary in summaries
        ]
        ax.annotate(
            "n=" + "/".join(map(str, counts)),
            (generation, 0),
            textcoords="offset points",
            xytext=(0, 4),
            ha="center",
            fontsize=7,
            color="gray",
            xycoords=("data", "axes fraction"),
        )
    ax.set_xticks(generations)
    ax.set_ylabel(ylabel)
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.legend(fontsize=8)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictor-only-run", type=Path, required=True)
    parser.add_argument("--coevolution-run", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, default=SURROGATE_DIR / "run_nb301")
    parser.add_argument("--results-dir", type=Path, default=SURROGATE_DIR / "results")
    parser.add_argument("--dataset", default="cifar10")
    parser.add_argument("--seed", type=int, default=242)
    parser.add_argument(
        "--predictor-only-label", default="Predictor-only evolution"
    )
    parser.add_argument(
        "--coevolution-label", default="Predictor + search co-evolution"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "Run visualization/nb301_mode_comparison.png",
    )
    args = parser.parse_args()

    run_dirs = [args.predictor_only_run, args.coevolution_run]
    run_dirs = [
        path if path.is_absolute() or path.exists() else REPO_ROOT / path
        for path in run_dirs
    ]
    labels = [args.predictor_only_label, args.coevolution_label]
    rows_by_mode = [
        _load_run_rows(
            run_dir, args.run_root, args.results_dir, args.dataset, args.seed, label
        )
        for run_dir, label in zip(run_dirs, labels)
    ]
    for run_dir, label, rows in zip(run_dirs, labels, rows_by_mode):
        if not rows:
            raise SystemExit(
                f"No NB301 metrics for {label} in {run_dir} "
                f"(dataset={args.dataset}, seed={args.seed})."
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(11, 6.5))
    _draw_metric_panel(
        ax, rows_by_mode, labels, ["tab:blue", "tab:orange"],
        "kendall_tau", "Kendall τ (all held-out architectures)",
    )
    ax.set_xlabel("LLM-GE generation (genes first recorded in that generation)")
    fig.suptitle(
        "NB301 predictor-only evolution vs predictor/search co-evolution\n"
        "solid circles = best; dotted squares = median",
    )
    sources = {
        label: ", ".join(sorted({row["tau_source"] for row in rows}))
        for label, rows in zip(labels, rows_by_mode)
    }
    source_caveat = (
        "Metric sources differ; use matched evaluator versions, holdouts, and budgets "
        "for a controlled comparison."
        if sources[labels[0]] != sources[labels[1]]
        else "Use matched holdouts and budgets for a controlled comparison."
    )
    fig.text(
        0.5, 0.01,
        "n= predictor-only/co-evolution genes at each generation. "
        f"Metric sources: predictor-only [{sources[labels[0]]}], "
        f"co-evolution [{sources[labels[1]]}]. {source_caveat}",
        ha="center", fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.06, 1, 0.92))
    fig.savefig(args.output, dpi=160)
    plt.close(fig)

    csv_path = args.output.with_suffix(".csv")
    with csv_path.open("w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "mode", "gene", "generation", "kendall_tau", "top10_tau",
                "tau_source", "top10_source",
            ],
        )
        writer.writeheader()
        for rows in rows_by_mode:
            writer.writerows(rows)
    print(f"Comparison plot: {args.output}")
    print(f"Per-gene comparison data: {csv_path}")


if __name__ == "__main__":
    main()
