"""Cluster the full NB301 CodeLlama embedding corpus with HDBSCAN.

Clustering is performed on PCA-reduced CodeLlama vectors, while the existing
full embedded t-SNE coordinates are used only for the visualization layout.
"""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import HDBSCAN
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


DEFAULT_CORPUS = (
    Path(__file__).parent
    / "Embedded_corpus"
    / "nb301_corpus_codellama_python_7b_embeddings.pkl"
)
DEFAULT_TSNE = (
    Path(__file__).parent
    / "Embedded_corpus"
    / "visualizations"
    / "nb301_full_embedded.csv"
)
DEFAULT_OUTPUT = (
    Path(__file__).parent
    / "Embedded_corpus"
    / "visualizations"
    / "nb301_full_embedded_codellama_hdbscan"
)
DEFAULT_EMBEDDING_COLUMN = (
    "codellama_python_7b_pytorch_code_exclude_helper_int8_embedding"
)


def _parse_vector(value: object) -> np.ndarray:
    if isinstance(value, np.ndarray):
        vector = value
    elif isinstance(value, (list, tuple)):
        vector = np.asarray(value)
    elif isinstance(value, str):
        try:
            vector = np.asarray(json.loads(value))
        except json.JSONDecodeError:
            vector = np.asarray(ast.literal_eval(value))
    else:
        raise TypeError(f"Unsupported embedding value type: {type(value).__name__}")
    vector = vector.astype(np.float32, copy=False)
    if vector.ndim != 1 or vector.size == 0 or not np.isfinite(vector).all():
        raise ValueError("Embeddings must be finite, non-empty vectors")
    return vector


def _embedding_matrix(dataframe: pd.DataFrame, column: str) -> np.ndarray:
    if column not in dataframe:
        available = [name for name in dataframe if "embedding" in name.lower()]
        raise KeyError(f"Missing {column!r}; available embedding columns: {available}")
    rows = [_parse_vector(value) for value in dataframe[column]]
    dimensions = {row.size for row in rows}
    if len(dimensions) != 1:
        raise ValueError(f"Embedding vectors have inconsistent dimensions: {dimensions}")
    return np.vstack(rows)


def run(
    corpus_path: Path,
    tsne_path: Path,
    output_prefix: Path,
    embedding_column: str,
    pca_components: int,
    min_cluster_size: int,
    min_samples: int | None,
    random_state: int,
) -> None:
    corpus = pd.read_pickle(corpus_path)
    tsne = pd.read_csv(tsne_path)
    if len(corpus) != len(tsne):
        raise ValueError(f"Corpus and t-SNE rows differ: {len(corpus)} vs {len(tsne)}")
    if "arch_string" not in corpus or "arch_string" not in tsne:
        raise KeyError("Both inputs must contain arch_string")
    if not corpus["arch_string"].equals(tsne["arch_string"]):
        raise ValueError("Corpus and t-SNE rows are not in the same architecture order")

    vectors = _embedding_matrix(corpus, embedding_column)
    components = min(pca_components, vectors.shape[0] - 1, vectors.shape[1])
    reduced = PCA(n_components=components, random_state=random_state).fit_transform(
        StandardScaler().fit_transform(vectors)
    )
    clusterer = HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        cluster_selection_method="eom",
    )
    labels = clusterer.fit_predict(reduced)

    result = tsne[["arch_string", "val_accuracy", "tsne_x", "tsne_y"]].copy()
    result["codellama_hdbscan_cluster"] = labels
    result["codellama_pca_dimensions"] = components
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_prefix.with_suffix(".csv"), index=False)
    result.to_pickle(output_prefix.with_suffix(".pkl"))
    np.savez_compressed(
        output_prefix.with_suffix(".npz"),
        hdbscan_labels=labels,
        pca_coordinates=reduced,
    )

    figure, axis = plt.subplots(figsize=(12, 9))
    clusters = sorted(set(labels) - {-1})
    palette = plt.get_cmap("gist_ncar", max(len(clusters), 1))
    for index, cluster in enumerate(clusters):
        selected = labels == cluster
        axis.scatter(
            tsne.loc[selected, "tsne_x"],
            tsne.loc[selected, "tsne_y"],
            s=12,
            alpha=0.75,
            color=palette(index),
            label=f"Cluster {cluster}",
        )
    noise = labels == -1
    if noise.any():
        axis.scatter(
            tsne.loc[noise, "tsne_x"],
            tsne.loc[noise, "tsne_y"],
            s=9,
            alpha=0.35,
            color="black",
            label="Noise",
        )
    axis.set_title(
        f"NB301 full embedded t-SNE colored by CodeLlama HDBSCAN "
        f"({len(clusters)} clusters)"
    )
    axis.set_xlabel("t-SNE dimension 1")
    axis.set_ylabel("t-SNE dimension 2")
    axis.legend(loc="upper left", bbox_to_anchor=(1.02, 1), fontsize="small")
    figure.tight_layout(rect=(0, 0, 0.8, 1))
    figure.savefig(output_prefix.with_suffix(".png"), dpi=200, bbox_inches="tight")
    plt.close(figure)
    print(
        f"Saved {len(result):,} rows, {len(clusters)} clusters, "
        f"{int(noise.sum()):,} noise points to {output_prefix}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--tsne", type=Path, default=DEFAULT_TSNE)
    parser.add_argument("--output-prefix", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--embedding-column", default=DEFAULT_EMBEDDING_COLUMN)
    parser.add_argument("--pca-components", type=int, default=50)
    parser.add_argument("--min-cluster-size", type=int, default=25)
    parser.add_argument("--min-samples", type=int, default=None)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()
    run(
        args.corpus,
        args.tsne,
        args.output_prefix,
        args.embedding_column,
        args.pca_components,
        args.min_cluster_size,
        args.min_samples,
        args.random_state,
    )


if __name__ == "__main__":
    main()
