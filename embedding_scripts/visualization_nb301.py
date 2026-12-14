"""Run the NB301 CodeBERT -> PCA -> HDBSCAN analysis."""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from sklearn.cluster import HDBSCAN
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from scipy.stats import kendalltau, spearmanr


DEFAULT_CORPUS = Path(__file__).parent / "Embedded_corpus" / "nb301_corpus_codebert_embeddings.pkl"
DEFAULT_EMBEDDING_COLUMN = "codebert_pytorch_code_exclude_helper_fp32_embedding"
def _parse_architecture(value: str) -> tuple[list[tuple[str, int]], list[tuple[str, int]]]:
    try:
        normal_text, reduction_text = value.split("|", maxsplit=1)
        normal_text = normal_text.removeprefix("normal[").removesuffix("]")
        reduction_text = reduction_text.removeprefix("reduce[").removesuffix("]")

        def parse_cell(text: str) -> list[tuple[str, int]]:
            return [
                (operation, int(source))
                for item in text.split(";")
                if item
                for operation, source in [item.split(":")]
            ]

        normal, reduction = parse_cell(normal_text), parse_cell(reduction_text)
    except (ValueError, TypeError) as error:
        raise ValueError(f"Invalid NB301 architecture string: {value!r}") from error
    if len(normal) != 8 or len(reduction) != 8:
        raise ValueError("Each NB301 cell must contain exactly 8 edges")
    return normal, reduction


def _parse_embedding(value: object) -> np.ndarray:
    if isinstance(value, np.ndarray):
        vector = value.astype(np.float32, copy=False)
    elif isinstance(value, (list, tuple)):
        vector = np.asarray(value, dtype=np.float32)
    elif isinstance(value, str):
        text = value.strip()
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            parsed = ast.literal_eval(text)
        vector = np.asarray(parsed, dtype=np.float32)
    else:
        raise TypeError(f"Unsupported embedding value type: {type(value).__name__}")
    if vector.ndim != 1 or vector.size == 0:
        raise ValueError(f"Expected a non-empty embedding vector, got {vector.shape}")
    if not np.isfinite(vector).all():
        raise ValueError("Embedding contains NaN or infinite values")
    return vector


def _embedding_matrix(
    dataframe: pd.DataFrame, embedding_column: str
) -> np.ndarray:
    if embedding_column not in dataframe:
        raise KeyError(
            f"Embedding column {embedding_column!r} was not found. "
            f"Available columns: {[c for c in dataframe if 'embedding' in c.lower()]}"
        )
    rows = [_parse_embedding(value) for value in dataframe[embedding_column]]
    dimensions = {row.shape[0] for row in rows}
    if len(dimensions) != 1:
        raise ValueError(f"Embedding vectors have inconsistent dimensions: {dimensions}")
    return np.vstack(rows)


def _architecture_statistics(dataframe: pd.DataFrame) -> pd.DataFrame:
    statistics = []
    operations = (
        "max_pool_3x3",
        "avg_pool_3x3",
        "skip_connect",
        "sep_conv_3x3",
        "sep_conv_5x5",
        "dil_conv_3x3",
        "dil_conv_5x5",
    )
    for arch_string, validation_accuracy in zip(
        dataframe["arch_string"], dataframe["val_accuracy"]
    ):
        normal, reduction = _parse_architecture(arch_string)
        cells = normal + reduction
        normal_skip = sum(operation == "skip_connect" for operation, _ in normal)
        reduction_skip = sum(
            operation == "skip_connect" for operation, _ in reduction
        )
        row = {
                "validation_accuracy": float(validation_accuracy),
                "skip_connect_count": sum(
                    operation == "skip_connect" for operation, _ in cells
                ),
                "sep_conv_count": sum(
                    operation in {"sep_conv_3x3", "sep_conv_5x5"}
                    for operation, _ in cells
                ),
                "cell_type": (
                    "normal-dominant"
                    if normal_skip > reduction_skip
                    else "reduction-dominant"
                    if reduction_skip > normal_skip
                    else "balanced"
                ),
            }
        row.update(
            {
                f"operation_{operation}_count": sum(
                    current_operation == operation
                    for current_operation, _ in cells
                )
                for operation in operations
            }
        )
        statistics.append(row)
    return pd.DataFrame(statistics, index=dataframe.index)


def _save_cluster_analysis(
    dataframe: pd.DataFrame,
    pca_features: np.ndarray,
    labels: np.ndarray,
    statistics: pd.DataFrame,
    output_prefix: Path,
    *,
    samples_per_cluster: int,
    random_state: int,
) -> None:
    """Write stratified architecture samples, cluster features, and a cluster graph."""
    clusters = sorted(set(labels) - {-1})
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    operation_columns = [
        column for column in statistics if column.startswith("operation_")
    ]
    summary_rows = []
    sample_frames = []
    random_state_generator = np.random.default_rng(random_state)
    summary_by_cluster = {}

    for cluster in sorted(set(labels)):
        selected = np.flatnonzero(labels == cluster)
        cluster_stats = statistics.iloc[selected]
        accuracies = cluster_stats["validation_accuracy"].to_numpy()
        operation_means = cluster_stats[operation_columns].mean()
        dominant_operation = operation_means.idxmax().removeprefix(
            "operation_"
        ).removesuffix("_count")
        best_position = selected[int(np.argmax(accuracies))]
        summary = {
            "cluster": int(cluster),
            "architecture_count": int(len(selected)),
            "mean_validation_accuracy": float(np.mean(accuracies)),
            "median_validation_accuracy": float(np.median(accuracies)),
            "best_validation_accuracy": float(np.max(accuracies)),
            "best_arch_string": dataframe.iloc[best_position]["arch_string"],
            "dominant_operation": dominant_operation,
        }
        summary.update(
            {
                f"mean_{column}": float(operation_means[column])
                for column in operation_columns
            }
        )
        summary_rows.append(summary)
        summary_by_cluster[int(cluster)] = summary

        sample_count = min(samples_per_cluster, len(selected))
        sample_indices = random_state_generator.choice(
            selected, size=sample_count, replace=False
        )
        for sample_index in sample_indices:
            sample = {
                "cluster": int(cluster),
                "sample_type": "random",
                "arch_string": dataframe.iloc[sample_index]["arch_string"],
                "val_accuracy": float(
                    statistics.iloc[sample_index]["validation_accuracy"]
                ),
            }
            sample.update(
                {
                    column: int(statistics.iloc[sample_index][column])
                    for column in operation_columns
                }
            )
            sample_frames.append(sample)

        best_sample = {
            "cluster": int(cluster),
            "sample_type": "best_accuracy",
            "arch_string": dataframe.iloc[best_position]["arch_string"],
            "val_accuracy": float(np.max(accuracies)),
        }
        best_sample.update(
            {
                column: int(statistics.iloc[best_position][column])
                for column in operation_columns
            }
        )
        sample_frames.append(best_sample)

    pd.DataFrame(summary_rows).to_csv(
        output_prefix.with_name(f"{output_prefix.name}_cluster_summary.csv"),
        index=False,
    )
    pd.DataFrame(sample_frames).to_csv(
        output_prefix.with_name(f"{output_prefix.name}_cluster_samples.csv"),
        index=False,
    )
    feature_columns = [
        "skip_connect_count",
        "sep_conv_count",
        *operation_columns,
    ]
    accuracy = statistics["validation_accuracy"]
    feature_correlations = pd.DataFrame(
        [
            {
                "feature": column,
                "pearson_r": float(statistics[column].corr(accuracy)),
                "spearman_rho": float(
                    statistics[column].rank().corr(accuracy.rank())
                ),
            }
            for column in feature_columns
        ]
    ).sort_values("spearman_rho", ascending=False)
    feature_correlations.to_csv(
        output_prefix.with_name(
            f"{output_prefix.name}_feature_correlations.csv"
        ),
        index=False,
    )

    figure, axis = plt.subplots(figsize=(16, 10))
    graph = nx.Graph()
    centroids = {}
    cluster_means = {}
    cluster_sizes = {}
    cluster_features = {}
    for cluster in clusters:
        selected = labels == cluster
        centroid = pca_features[selected].mean(axis=0)
        centroids[cluster] = centroid
        cluster_stats = statistics.iloc[np.flatnonzero(selected)]
        means = cluster_stats[operation_columns].mean()
        dominant = means.idxmax().removeprefix("operation_").removesuffix("_count")
        cluster_features[cluster] = dominant
        cluster_means[cluster] = float(
            cluster_stats["validation_accuracy"].mean()
        )
        cluster_sizes[cluster] = int(selected.sum())
        graph.add_node(cluster)

    for cluster, centroid in centroids.items():
        nearest = sorted(
            (other for other in clusters if other != cluster),
            key=lambda other: np.linalg.norm(centroid - centroids[other]),
        )[:3]
        for other in nearest:
            distance = np.linalg.norm(centroid - centroids[other])
            graph.add_edge(cluster, other, weight=1.0 / (distance + 1e-6))

    layout = nx.spring_layout(
        graph, seed=random_state, weight="weight", iterations=100
    )
    if graph.number_of_edges():
        nx.draw_networkx_edges(
            graph,
            layout,
            ax=axis,
            edge_color="#667085",
            alpha=0.2,
            width=0.7,
        )
    if clusters:
        accuracies = np.asarray(list(cluster_means.values()))
        low, high = float(accuracies.min()), float(accuracies.max())
        if low == high:
            low, high = low - 0.5, high + 0.5
        nodes = axis.scatter(
            [layout[cluster][0] for cluster in clusters],
            [layout[cluster][1] for cluster in clusters],
            s=[
                40 + 25 * np.sqrt(cluster_sizes[cluster])
                for cluster in clusters
            ],
            c=[cluster_means[cluster] for cluster in clusters],
            cmap="viridis",
            vmin=low,
            vmax=high,
            edgecolors="white",
            linewidths=0.8,
            zorder=3,
        )
        ranked_clusters = sorted(
            clusters,
            key=lambda cluster: (
                cluster_means[cluster],
                summary_by_cluster[cluster]["best_validation_accuracy"],
            ),
            reverse=True,
        )
        labels_to_draw = {
            cluster: f"C{cluster}" for cluster in ranked_clusters[:8]
        }
        nx.draw_networkx_labels(
            graph,
            layout,
            labels=labels_to_draw,
            font_size=6,
            font_color="black",
            ax=axis,
        )
        colorbar_axis = figure.add_axes([0.70, 0.22, 0.015, 0.60])
        figure.colorbar(
            nodes,
            cax=colorbar_axis,
            label="Cluster mean validation accuracy",
        )
        ranking_axis = figure.add_axes([0.75, 0.12, 0.23, 0.78])
        ranking_axis.axis("off")
        ranking_lines = [
            "Highest mean accuracy clusters",
            "Cluster  Mean  Best  Dominant operation",
        ]
        ranking_lines.extend(
            f"C{cluster:<5} {cluster_means[cluster]:>5.2f}  "
            f"{summary_by_cluster[cluster]['best_validation_accuracy']:>5.2f}  "
            f"{cluster_features[cluster]}"
            for cluster in ranked_clusters[:15]
        )
        ranking_axis.text(
            0,
            1,
            "\n".join(ranking_lines),
            va="top",
            family="monospace",
            fontsize=9,
            linespacing=1.6,
        )
    else:
        axis.text(
            0.5,
            0.5,
            "HDBSCAN found no clusters; all architectures are noise",
            transform=axis.transAxes,
            ha="center",
            va="center",
        )

    axis.set_title(
        "NB301 architecture cluster similarity graph\n"
        "Edges connect nearest PCA-feature clusters; node color=mean accuracy, "
        "size=population; side table ranks high-accuracy clusters"
    )
    axis.set_axis_off()
    axis.set_position([0.02, 0.08, 0.65, 0.84])
    figure.savefig(
        output_prefix.with_name(f"{output_prefix.name}_cluster_graph.png"),
        dpi=200,
        bbox_inches="tight",
    )
    plt.close(figure)


def _save_value_plot(
    coordinates: np.ndarray,
    values: np.ndarray,
    output_path: Path,
    title: str,
    colorbar_label: str,
) -> None:
    figure, axis = plt.subplots(figsize=(13, 9))
    vmin, vmax = np.percentile(values, [5, 95])
    scatter = axis.scatter(
        coordinates[:, 0], coordinates[:, 1], c=values, cmap="viridis",
        s=14, alpha=0.8, vmin=vmin, vmax=vmax,
    )
    axis.set_title(title)
    axis.set_xlabel("PCA dimension 1")
    axis.set_ylabel("PCA dimension 2")
    figure.colorbar(scatter, ax=axis, label=colorbar_label)
    figure.tight_layout()
    figure.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(figure)


def run_knn_regression(
    corpus_path: str | Path,
    output_path: str | Path,
    *,
    embedding_column: str = DEFAULT_EMBEDDING_COLUMN,
    n_neighbors: int = 15,
    test_size: float = 0.2,
    random_state: int = 42,
    scale: bool = True,
) -> dict[str, float | int | str]:
    """Evaluate kNN accuracy regression using the full embedding vectors."""
    corpus_path, output_path = Path(corpus_path), Path(output_path)
    if not corpus_path.is_file():
        raise FileNotFoundError(f"Corpus does not exist: {corpus_path}")
    dataframe = pd.read_pickle(corpus_path)
    if "val_accuracy" not in dataframe:
        raise KeyError("Corpus must contain a val_accuracy column")
    if not 1 <= n_neighbors < len(dataframe):
        raise ValueError("n_neighbors must be at least 1 and smaller than corpus size")
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1")

    vectors = _embedding_matrix(dataframe, embedding_column)
    targets = pd.to_numeric(dataframe["val_accuracy"], errors="coerce").to_numpy(
        dtype=np.float64
    )
    if not np.isfinite(targets).all():
        raise ValueError("val_accuracy contains non-finite values")
    x_train, x_test, y_train, y_test = train_test_split(
        vectors, targets, test_size=test_size, random_state=random_state
    )
    scaler = StandardScaler().fit(x_train) if scale else None
    if scaler is not None:
        x_train, x_test = scaler.transform(x_train), scaler.transform(x_test)
    model = KNeighborsRegressor(
        n_neighbors=n_neighbors, weights="distance", n_jobs=1
    ).fit(x_train, y_train)
    predictions = np.concatenate(
        [model.predict(x_test[start:start + 256]) for start in range(0, len(x_test), 256)]
    )
    spearman, _ = spearmanr(y_test, predictions)
    kendall, _ = kendalltau(y_test, predictions)
    metrics = {
        "embedding_column": embedding_column,
        "vector_dimensions": int(vectors.shape[1]),
        "train_samples": int(len(y_train)),
        "test_samples": int(len(y_test)),
        "n_neighbors": n_neighbors,
        "spearman_rho": float(spearman),
        "kendall_tau": float(kendall),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {"true_accuracy": y_test, "predicted_accuracy": predictions}
    ).to_csv(output_path.with_suffix(".predictions.csv"), index=False)
    output_path.with_suffix(".json").write_text(
        json.dumps(metrics, indent=2) + "\n"
    )
    print(json.dumps(metrics, indent=2))
    return metrics


def _save_category_plot(
    coordinates: np.ndarray,
    values: pd.Series,
    output_path: Path,
    title: str,
) -> None:
    figure, axis = plt.subplots(figsize=(13, 9))
    categories = sorted(values.unique())
    colors = plt.get_cmap("Set2")(np.linspace(0, 1, len(categories)))
    for color, category in zip(colors, categories):
        selected = values.to_numpy() == category
        axis.scatter(
            coordinates[selected, 0], coordinates[selected, 1],
            color=color, s=14, alpha=0.8, label=category,
        )
    axis.set_title(title)
    axis.set_xlabel("PCA dimension 1")
    axis.set_ylabel("PCA dimension 2")
    axis.legend(title="Cell type")
    figure.tight_layout()
    figure.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(figure)


def visualize_codebert_pca_hdbscan(
    corpus_path: str | Path,
    output_prefix: str | Path,
    *,
    random_state: int = 42,
    scale: bool = True,
    pca_components: int = 30,
    min_cluster_size: int = 5,
    min_samples: int | None = 1,
    embedding_column: str = DEFAULT_EMBEDDING_COLUMN,
    samples_per_cluster: int = 3,
) -> pd.DataFrame:
    """Cluster CodeBERT vectors after PCA and plot the PCA geometry."""
    corpus_path, output_prefix = Path(corpus_path), Path(output_prefix)
    if not corpus_path.is_file():
        raise FileNotFoundError(f"Corpus does not exist: {corpus_path}")
    dataframe = pd.read_pickle(corpus_path)
    if len(dataframe) < 3:
        raise ValueError("At least three architectures are required")
    if samples_per_cluster < 1:
        raise ValueError("samples_per_cluster must be at least 1")
    embeddings = _embedding_matrix(dataframe, embedding_column)
    features = StandardScaler().fit_transform(embeddings) if scale else embeddings
    pca_components = min(pca_components, features.shape[0] - 1, features.shape[1])
    if pca_components < 2:
        raise ValueError("pca_components must be at least 2")
    reduced = PCA(n_components=pca_components, random_state=random_state).fit_transform(
        features
    )
    clusterer = HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples if min_samples is not None else 1,
        metric="euclidean",
        cluster_selection_method="eom",
    )
    labels = clusterer.fit_predict(reduced)
    coordinates = reduced[:, :2]

    result = dataframe.copy()
    result["pca_x"], result["pca_y"] = coordinates[:, 0], coordinates[:, 1]
    result["hdbscan_cluster"] = labels
    statistics = _architecture_statistics(dataframe)
    for column in statistics:
        result[column] = statistics[column]
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    result.to_pickle(output_prefix.with_suffix(".pkl"))
    result.to_csv(output_prefix.with_suffix(".csv"), index=False)
    np.savez_compressed(
        output_prefix.with_name(f"{output_prefix.name}_pca_hdbscan.npz"),
        pca_coordinates=reduced,
        hdbscan_labels=labels,
    )
    _save_cluster_analysis(
        dataframe,
        reduced,
        labels,
        statistics,
        output_prefix,
        samples_per_cluster=samples_per_cluster,
        random_state=random_state,
    )
    _save_value_plot(
        coordinates, statistics["validation_accuracy"].to_numpy(),
        output_prefix.with_name(f"{output_prefix.name}_pca_validation_accuracy.png"),
        "NAS-Bench-301 PCA colored by validation accuracy",
        "Validation accuracy",
    )
    _save_value_plot(
        coordinates, statistics["skip_connect_count"].to_numpy(),
        output_prefix.with_name(f"{output_prefix.name}_pca_skip_connects.png"),
        "NAS-Bench-301 PCA colored by skip-connect count",
        "Skip-connect count",
    )
    _save_value_plot(
        coordinates, statistics["sep_conv_count"].to_numpy(),
        output_prefix.with_name(f"{output_prefix.name}_pca_sep_convs.png"),
        "NAS-Bench-301 PCA colored by separable-convolution count",
        "Separable-convolution count",
    )
    _save_category_plot(
        coordinates, statistics["cell_type"],
        output_prefix.with_name(f"{output_prefix.name}_pca_cell_type.png"),
        "NAS-Bench-301 PCA colored by dominant cell type",
    )
    print(f"Architectures: {len(result)}")
    print(f"Pipeline: CodeBERT ({embedding_column}) -> PCA -> HDBSCAN")
    print(f"PCA dimensions: {pca_components}")
    print(f"HDBSCAN min_cluster_size: {min_cluster_size}")
    print(f"HDBSCAN clusters: {len(set(labels) - {-1})}")
    print(f"HDBSCAN noise points: {int(np.sum(labels == -1))}")
    print(f"Saved results with prefix: {output_prefix}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run NB301 CodeBERT embeddings, PCA, and HDBSCAN."
    )
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--output-prefix", type=Path, required=True)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--no-scale", action="store_true")
    parser.add_argument("--pca-components", type=int, default=30)
    parser.add_argument("--min-cluster-size", type=int, default=5)
    parser.add_argument("--min-samples", type=int, default=1)
    parser.add_argument(
        "--samples-per-cluster",
        type=int,
        default=3,
        help="Number of random architectures to export from each cluster (plus its best).",
    )
    parser.add_argument("--embedding-column", default=DEFAULT_EMBEDDING_COLUMN)
    parser.add_argument(
        "--run-knn",
        action="store_true",
        help="Also evaluate kNN regression using the full embedding vectors.",
    )
    parser.add_argument(
        "--knn-only",
        action="store_true",
        help="Skip clustering plots and only run kNN regression.",
    )
    parser.add_argument("--knn-neighbors", type=int, default=15)
    parser.add_argument("--knn-test-size", type=float, default=0.2)
    parser.add_argument("--knn-output", type=Path)
    args = parser.parse_args()
    if not args.knn_only:
        visualize_codebert_pca_hdbscan(
            args.corpus, args.output_prefix, random_state=args.random_state,
            scale=not args.no_scale, pca_components=args.pca_components,
            min_cluster_size=args.min_cluster_size, min_samples=args.min_samples,
            embedding_column=args.embedding_column,
            samples_per_cluster=args.samples_per_cluster,
        )
    if args.run_knn or args.knn_only:
        run_knn_regression(
            args.corpus,
            args.knn_output or args.output_prefix.with_name(
                f"{args.output_prefix.name}_knn"
            ),
            embedding_column=args.embedding_column,
            n_neighbors=args.knn_neighbors,
            test_size=args.knn_test_size,
            random_state=args.random_state,
            scale=not args.no_scale,
        )


if __name__ == "__main__":
    main()
