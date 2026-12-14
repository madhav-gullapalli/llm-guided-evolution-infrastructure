"""Cluster the saved NB301 t-SNE layouts and export numbered cluster plots."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import HDBSCAN

if __package__:
    from .visualization_nb301 import _architecture_statistics
else:
    from visualization_nb301 import _architecture_statistics


VISUALIZATION_DIR = Path(__file__).parent / "Embedded_corpus" / "visualizations"
INPUTS = {
    "full": VISUALIZATION_DIR / "nb301_full_embedded.csv",
    "top-10-percent": VISUALIZATION_DIR / "nb301_top_10_percent_embedded.csv",
}


def _cluster_plot(dataframe: pd.DataFrame, output_path: Path, title: str) -> None:
    labels = dataframe["cluster"].to_numpy()
    coordinates = dataframe[["tsne_x", "tsne_y"]].to_numpy()
    clusters = sorted(set(labels) - {-1})
    colors = plt.get_cmap("gist_ncar", max(len(clusters), 1))

    figure, axis = plt.subplots(figsize=(13, 9))
    for color_index, cluster in enumerate(clusters):
        selected = labels == cluster
        axis.scatter(
            coordinates[selected, 0],
            coordinates[selected, 1],
            color=colors(color_index),
            s=18,
            alpha=0.82,
            edgecolors="white",
            linewidths=0.25,
            label=str(cluster),
        )
        center = np.median(coordinates[selected], axis=0)
        axis.annotate(
            str(cluster),
            center,
            ha="center",
            va="center",
            fontsize=9,
            fontweight="bold",
            zorder=5,
            bbox={
                "boxstyle": "round,pad=0.25",
                "facecolor": "white",
                "edgecolor": "#555555",
                "linewidth": 0.8,
                "alpha": 0.95,
            },
        )

    noise = labels == -1
    if noise.any():
        axis.scatter(
            coordinates[noise, 0],
            coordinates[noise, 1],
            color="#777777",
            s=12,
            alpha=0.45,
            edgecolors="none",
            label="Noise",
        )

    axis.set_title(f"{title} - HDBSCAN clusters ({len(clusters)} clusters)")
    axis.set_xlabel("t-SNE Dimension 1")
    axis.set_ylabel("t-SNE Dimension 2")
    axis.legend(
        title="Cluster",
        loc="upper left",
        bbox_to_anchor=(1.01, 1),
        borderaxespad=0,
        fontsize=8,
        ncol=1,
    )
    figure.tight_layout(rect=(0, 0, 0.84, 1))
    figure.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(figure)


def cluster_tsne_csv(
    input_path: str | Path,
    output_prefix: str | Path | None = None,
    *,
    min_cluster_size: int = 75,
    min_samples: int = 10,
    samples_per_cluster: int = 3,
    random_state: int = 42,
) -> pd.DataFrame:
    """Cluster a saved t-SNE coordinate CSV and export plots and samples."""
    input_path = Path(input_path)
    if not input_path.is_file():
        raise FileNotFoundError(f"t-SNE coordinate file does not exist: {input_path}")
    if min_cluster_size < 2:
        raise ValueError("min_cluster_size must be at least 2")
    if min_samples < 1:
        raise ValueError("min_samples must be at least 1")
    if samples_per_cluster < 1:
        raise ValueError("samples_per_cluster must be at least 1")

    dataframe = pd.read_csv(input_path)
    required = {"arch_string", "val_accuracy", "tsne_x", "tsne_y"}
    missing = required.difference(dataframe.columns)
    if missing:
        raise KeyError(f"{input_path} is missing required columns: {sorted(missing)}")
    coordinates = dataframe[["tsne_x", "tsne_y"]].to_numpy(dtype=np.float64)
    if not np.isfinite(coordinates).all():
        raise ValueError(f"{input_path} contains invalid t-SNE coordinates")

    labels = HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        metric="euclidean",
        cluster_selection_method="eom",
    ).fit_predict(coordinates)
    dataframe["cluster"] = labels
    statistics = _architecture_statistics(dataframe)
    output_prefix = (
        Path(output_prefix)
        if output_prefix is not None
        else input_path.with_name(f"{input_path.stem}_clustered")
    )
    output_prefix.parent.mkdir(parents=True, exist_ok=True)

    dataframe.to_csv(output_prefix.with_suffix(".csv"), index=False)
    _cluster_plot(
        dataframe,
        output_prefix.with_suffix(".png"),
        input_path.stem.replace("_", " "),
    )

    operation_columns = [
        column for column in statistics if column.startswith("operation_")
    ]
    summary_rows = []
    sample_rows = []
    rng = np.random.default_rng(random_state)
    for cluster in sorted(set(labels)):
        indices = np.flatnonzero(labels == cluster)
        cluster_stats = statistics.iloc[indices]
        accuracies = cluster_stats["validation_accuracy"].to_numpy()
        operation_means = cluster_stats[operation_columns].mean()
        dominant_operation = operation_means.idxmax().removeprefix(
            "operation_"
        ).removesuffix("_count")
        best_index = indices[int(np.argmax(accuracies))]
        summary = {
            "cluster": int(cluster),
            "architecture_count": int(len(indices)),
            "mean_validation_accuracy": float(np.mean(accuracies)),
            "median_validation_accuracy": float(np.median(accuracies)),
            "best_validation_accuracy": float(np.max(accuracies)),
            "best_arch_string": dataframe.iloc[best_index]["arch_string"],
            "dominant_operation": dominant_operation,
        }
        summary.update(
            {
                f"mean_{column}": float(operation_means[column])
                for column in operation_columns
            }
        )
        summary_rows.append(summary)

        sampled_indices = rng.choice(
            indices, size=min(samples_per_cluster, len(indices)), replace=False
        )
        for sample_index in sampled_indices:
            sample_rows.append(
                {
                    "cluster": int(cluster),
                    "sample_type": "random",
                    "arch_string": dataframe.iloc[sample_index]["arch_string"],
                    "val_accuracy": float(
                        statistics.iloc[sample_index]["validation_accuracy"]
                    ),
                    **{
                        column: int(statistics.iloc[sample_index][column])
                        for column in operation_columns
                    },
                }
            )
        sample_rows.append(
            {
                "cluster": int(cluster),
                "sample_type": "best_accuracy",
                "arch_string": dataframe.iloc[best_index]["arch_string"],
                "val_accuracy": float(np.max(accuracies)),
                **{
                    column: int(statistics.iloc[best_index][column])
                    for column in operation_columns
                },
            }
        )

    pd.DataFrame(summary_rows).to_csv(
        output_prefix.with_name(f"{output_prefix.name}_cluster_summary.csv"),
        index=False,
    )
    pd.DataFrame(sample_rows).to_csv(
        output_prefix.with_name(f"{output_prefix.name}_cluster_samples.csv"),
        index=False,
    )

    correlation_features = ["skip_connect_count", "sep_conv_count", *operation_columns]
    accuracy = statistics["validation_accuracy"]

    def correlation(feature: str, rank: bool) -> float:
        values = statistics[feature]
        if values.nunique() < 2 or accuracy.nunique() < 2:
            return float("nan")
        if rank:
            values, target = values.rank(), accuracy.rank()
        else:
            target = accuracy
        return float(values.corr(target))

    pd.DataFrame(
        [
            {
                "feature": feature,
                "pearson_r": correlation(feature, rank=False),
                "spearman_rho": correlation(feature, rank=True),
            }
            for feature in correlation_features
        ]
    ).sort_values("spearman_rho", ascending=False).to_csv(
        output_prefix.with_name(f"{output_prefix.name}_feature_correlations.csv"),
        index=False,
    )

    print(
        f"{input_path.name}: {len(dataframe)} architectures, "
        f"{len(set(labels) - {-1})} clusters, "
        f"{int(np.sum(labels == -1))} noise points. "
        f"Outputs: {output_prefix}"
    )
    return dataframe


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        choices=["full", "top-10-percent", "both"],
        default="both",
        help="Which saved t-SNE coordinate set to cluster.",
    )
    parser.add_argument("--min-cluster-size", type=int, default=75)
    parser.add_argument("--min-samples", type=int, default=10)
    parser.add_argument("--samples-per-cluster", type=int, default=3)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--output-directory", type=Path, default=VISUALIZATION_DIR)
    args = parser.parse_args()

    datasets = list(INPUTS) if args.dataset == "both" else [args.dataset]
    for name in datasets:
        input_path = INPUTS[name]
        output_prefix = args.output_directory / f"{input_path.stem}_clustered"
        cluster_tsne_csv(
            input_path,
            output_prefix,
            min_cluster_size=args.min_cluster_size,
            min_samples=args.min_samples,
            samples_per_cluster=args.samples_per_cluster,
            random_state=args.random_state,
        )


if __name__ == "__main__":
    main()
