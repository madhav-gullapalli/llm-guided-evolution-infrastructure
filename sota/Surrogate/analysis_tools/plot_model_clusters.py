#!/usr/bin/env python3
"""Cluster evolved NB301 surrogate/search-policy individuals by recorded features.

Repeat ``--run`` to combine outer runs; ``--max-models`` caps the map at 300 by default.
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.feature_extraction import DictVectorizer
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


REPO_ROOT = Path(__file__).resolve().parents[3]
SURROGATE_DIR = Path(__file__).resolve().parents[1]


def _flatten_features(value: Any, prefix: str = "") -> dict[str, Any]:
    flat = {}
    if isinstance(value, dict):
        for key, child in value.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            flat.update(_flatten_features(child, path))
    elif isinstance(value, (str, bool, int, float)) or value is None:
        if value is not None:
            flat[prefix] = value
    elif isinstance(value, (list, tuple)):
        if value and all(isinstance(item, (str, bool, int, float)) for item in value):
            flat[prefix] = ",".join(map(str, value))
    return flat


def _run_genes(run_dir: Path) -> set[str]:
    genes: set[str] = set()
    for path in (run_dir / "global_data").glob("global_gen_*.pkl"):
        with path.open("rb") as file:
            data = pickle.load(file)
        for key in ("GLOBAL_DATA", "GLOBAL_DATA_HIST", "GLOBAL_DATA_ANCESTRY"):
            genes.update(data.get(key, {}))
    genes.discard("model")
    return genes


def _load_gene_row(
    gene: str,
    run_root: Path,
    dataset: str,
    seed: int,
) -> dict[str, Any] | None:
    pattern = (
        f"nasbench301/{dataset}/**/"
        f"surrogate_metrics_trial_*_seed_{seed}.json"
    )
    paths = sorted((run_root / gene).glob(pattern), key=lambda path: path.stat().st_mtime)
    if not paths:
        return None

    metrics_path = paths[-1]
    metrics = json.loads(metrics_path.read_text())
    model_features = metrics.get("model_features")
    if not isinstance(model_features, dict):
        return None

    tau_values = metrics.get("kendall_tau", [])
    mse_values = metrics.get("mse", [])
    test_metrics = metrics.get("test_predictions") or {}
    test_tau = test_metrics.get("kendall_tau")
    if test_tau is None and tau_values:
        test_tau = tau_values[-1]
    def metric_or_nan(key: str) -> float:
        value = metrics.get(key)
        return float(value) if value is not None else math.nan

    return {
        "gene": gene,
        "metrics_path": str(metrics_path),
        "test_tau": float(test_tau) if test_tau is not None else math.nan,
        "test_mse": float(test_metrics.get("mse", mse_values[-1] if mse_values else math.nan)),
        "random_start_best_accuracy": metric_or_nan("random_start_best_accuracy"),
        "guided_best_accuracy": metric_or_nan("guided_best_accuracy"),
        "guided_mean_accuracy": metric_or_nan("guided_mean_accuracy"),
        "search_gain": metric_or_nan("search_gain"),
        "base_predictor": metrics.get("base_predictor") or "",
        "features": _flatten_features(model_features),
    }


def _collect_run_rows(
    run_dirs: list[Path],
    run_root: Path,
    dataset: str,
    seed: int,
) -> tuple[list[dict[str, Any]], int]:
    rows = []
    seen_genes = set()
    missing_features = 0
    for run_dir in run_dirs:
        if not (run_dir / "global_data").is_dir():
            raise FileNotFoundError(f"No global_data/ found under outer run {run_dir}")
        for gene in sorted(_run_genes(run_dir)):
            if gene in seen_genes:
                continue
            row = _load_gene_row(gene, run_root, dataset, seed)
            if row is None:
                missing_features += 1
                continue
            row["outer_run"] = run_dir.name
            rows.append(row)
            seen_genes.add(gene)
    return rows, missing_features


def _cluster(matrix: np.ndarray, seed: int) -> tuple[np.ndarray, int, float | None]:
    n_rows = matrix.shape[0]
    unique_rows = np.unique(matrix, axis=0).shape[0]
    if n_rows < 3 or unique_rows < 2:
        return np.zeros(n_rows, dtype=int), 1, None

    best_labels = None
    best_score = -math.inf
    best_k = 1
    for k in range(2, min(8, unique_rows, n_rows - 1) + 1):
        labels = KMeans(n_clusters=k, random_state=seed, n_init=10).fit_predict(matrix)
        if len(set(labels)) < 2:
            continue
        score = float(silhouette_score(matrix, labels))
        if score > best_score:
            best_labels, best_score, best_k = labels, score, k
    if best_labels is None:
        return np.zeros(n_rows, dtype=int), 1, None
    return best_labels, best_k, best_score


def _write_cluster_profiles(
    rows: list[dict[str, Any]],
    feature_names: list[str],
    output_path: Path,
) -> None:
    profiles = []
    for cluster in sorted({int(row["cluster"]) for row in rows}):
        members = [row for row in rows if int(row["cluster"]) == cluster]
        for feature in feature_names:
            values = [row["features"].get(feature) for row in members]
            values = [value for value in values if value is not None]
            if not values:
                continue
            numeric = all(isinstance(value, (int, float, bool)) for value in values)
            summary = (
                float(np.mean(values))
                if numeric
                else Counter(map(str, values)).most_common(1)[0][0]
            )
            profiles.append({
                "cluster": cluster,
                "n_models": len(members),
                "feature": feature,
                "cluster_mean_or_mode": summary,
            })
    pd.DataFrame(profiles).to_csv(output_path, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run",
        type=Path,
        action="append",
        required=True,
        help="Outer run directory containing global_data/; repeat to combine runs",
    )
    parser.add_argument("--run-root", type=Path, default=SURROGATE_DIR / "run_nb301")
    parser.add_argument("--dataset", default="cifar10")
    parser.add_argument("--seed", type=int, default=242)
    parser.add_argument(
        "--max-models",
        type=int,
        default=300,
        help="Use at most this many distinct models with saved feature metadata",
    )
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "Run visualization")
    parser.add_argument("--label-points", action="store_true", help="Label each point with its gene ID")
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    if args.max_models < 1:
        parser.error("--max-models must be at least 1")
    run_dirs = [
        path if path.is_absolute() or path.exists() else REPO_ROOT / path
        for path in args.run
    ]
    try:
        rows, missing_features = _collect_run_rows(
            run_dirs, args.run_root, args.dataset, args.seed
        )
    except FileNotFoundError as error:
        raise SystemExit(str(error)) from error
    if len(rows) < 2:
        raise SystemExit(
            f"Found {len(rows)} gene(s) with model_features for seed {args.seed}. "
            "Run evaluations with the current evaluator to save predictor, search-policy, "
            "and policy-code features before clustering."
        )
    if len(rows) < args.max_models:
        print(
            f"Requested up to {args.max_models} models, but found only "
            f"{len(rows)} distinct models with saved features."
        )
    if missing_features:
        print(
            f"Skipped {missing_features} gene(s) without usable per-gene "
            "model-feature metrics."
        )
    if len(rows) > args.max_models:
        selected = np.random.default_rng(args.random_state).choice(
            len(rows), size=args.max_models, replace=False
        )
        rows = [rows[index] for index in sorted(selected)]

    feature_maps = [row["features"] for row in rows]
    vectorizer = DictVectorizer(sparse=False)
    matrix = vectorizer.fit_transform(feature_maps)
    matrix = StandardScaler().fit_transform(matrix)
    labels, cluster_count, silhouette = _cluster(matrix, args.random_state)
    for row, label in zip(rows, labels):
        row["cluster"] = int(label)

    components = min(2, matrix.shape[0], matrix.shape[1])
    coords = PCA(n_components=components, random_state=args.random_state).fit_transform(matrix)
    if components == 1:
        coords = np.column_stack((coords[:, 0], np.zeros(len(rows))))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_label = (
        run_dirs[0].name if len(run_dirs) == 1 else f"{len(run_dirs)}_combined_runs"
    )
    stem = f"{run_label}_nb301_model_clusters_seed{args.seed}"
    all_features = sorted({key for row in rows for key in row["features"]})
    output_rows = []
    for index, row in enumerate(rows):
        output_rows.append({
            "outer_run": row["outer_run"],
            "gene": row["gene"],
            "cluster": row["cluster"],
            "base_predictor": row["base_predictor"],
            "test_tau": row["test_tau"],
            "test_mse": row["test_mse"],
            "random_start_best_accuracy": row["random_start_best_accuracy"],
            "guided_best_accuracy": row["guided_best_accuracy"],
            "guided_mean_accuracy": row["guided_mean_accuracy"],
            "search_gain": row["search_gain"],
            "pca_x": float(coords[index, 0]),
            "pca_y": float(coords[index, 1]),
            **row["features"],
        })
    point_data = pd.DataFrame(output_rows)
    point_data.to_csv(args.output_dir / f"{stem}.csv", index=False)
    _write_cluster_profiles(rows, all_features, args.output_dir / f"{stem}_profiles.csv")

    def save_map(path: Path, colors, cmap: str, colorbar_label: str, title: str, ticks=None):
        fig, ax = plt.subplots(figsize=(11, 8))
        scatter = ax.scatter(
            coords[:, 0],
            coords[:, 1],
            c=colors,
            cmap=cmap,
            vmin=-0.5 if ticks is not None else None,
            vmax=cluster_count - 0.5 if ticks is not None else None,
            s=65,
            edgecolors="black",
            linewidths=0.5,
            alpha=0.85,
        )
        ax.set_title(title)
        ax.set_xlabel("PCA component 1 (standardized model features)")
        ax.set_ylabel("PCA component 2")
        ax.grid(True, alpha=0.25)
        colorbar = fig.colorbar(scatter, ax=ax, ticks=ticks)
        colorbar.set_label(colorbar_label)
        if args.label_points:
            for index, row in enumerate(rows):
                ax.annotate(
                    row["gene"][:9],
                    coords[index],
                    xytext=(4, 3),
                    textcoords="offset points",
                    fontsize=7,
                )
        fig.tight_layout()
        fig.savefig(path, dpi=160)
        plt.close(fig)

    cluster_title = (
        f"Evolved NB301 surrogate/search-policy models — {run_label}\n"
        f"{len(rows)} models, {cluster_count} feature clusters"
        + (f", silhouette={silhouette:.2f}" if silhouette is not None else "")
    )
    cluster_path = args.output_dir / f"{stem}.png"
    save_map(
        cluster_path,
        labels,
        "tab20",
        "Feature cluster",
        cluster_title,
        ticks=range(cluster_count),
    )
    print(f"Cluster map: {cluster_path}")

    search_gains = np.asarray([row["search_gain"] for row in rows], dtype=float)
    if np.isfinite(search_gains).any():
        gain_path = args.output_dir / f"{stem}_search_gain.png"
        save_map(
            gain_path,
            search_gains,
            "viridis",
            "Guided best accuracy minus random-start best accuracy",
            f"NB301 search gain across evolved models — {run_label}\n"
            "PCA coordinates show model-feature similarity",
        )
        print(f"Search-gain map: {gain_path}")
    else:
        print("Search-gain map skipped: no saved search_gain values in this run.")
    print(f"Model feature table: {args.output_dir / f'{stem}.csv'}")
    print(f"Cluster feature profiles: {args.output_dir / f'{stem}_profiles.csv'}")


if __name__ == "__main__":
    main()
