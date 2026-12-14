"""Visualize NB301 corpora with t-SNE and no clustering.

Each corpus is projected using its native representation:
- Original_corpus: deterministic architecture operation/source features
- One-hot_corpus: vectors saved in ``nb301_path_analysis_encoding.npz``
- Embedded_corpus: CodeBERT vectors
"""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.manifold import TSNE


ROOT = Path(__file__).resolve().parent
DEFAULT_EMBEDDING_COLUMN = (
    "codebert_pytorch_code_exclude_helper_fp32_embedding"
)
CORPORA = {
    "original": {
        "corpus": ROOT / "Original_corpus" / "nb301_corpus.pkl",
        "output": ROOT / "Original_corpus" / "visualizations",
    },
    "one-hot": {
        "corpus": ROOT / "One-hot_corpus" / "nb301_onehot_analysis.pkl",
        "encoding": ROOT / "One-hot_corpus" / "nb301_path_analysis_encoding.npz",
        "output": ROOT / "One-hot_corpus" / "visualizations",
    },
    "embedded": {
        "corpus": ROOT / "Embedded_corpus" / "nb301_corpus_codebert_embeddings.pkl",
        "output": ROOT / "Embedded_corpus" / "visualizations",
    },
}


def _parse_architecture(value: object) -> tuple[list[tuple[str, int]], list[tuple[str, int]]]:
    if not isinstance(value, str):
        raise TypeError(f"Expected an architecture string, got {type(value).__name__}")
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
    except (TypeError, ValueError) as error:
        raise ValueError(f"Invalid NB301 architecture string: {value!r}") from error
    if len(normal) != 8 or len(reduction) != 8:
        raise ValueError("Each NB301 cell must contain exactly 8 edges")
    return normal, reduction


def _original_matrix(dataframe: pd.DataFrame) -> np.ndarray:
    """Encode each architecture as operation IDs and source indices."""
    operations = sorted(
        {
            operation
            for value in dataframe["arch_string"]
            for cell in _parse_architecture(value)
            for operation, _ in cell
        }
    )
    operation_ids = {operation: index for index, operation in enumerate(operations)}
    rows = []
    for value in dataframe["arch_string"]:
        row = []
        for cell in _parse_architecture(value):
            for operation, source in cell:
                row.extend((operation_ids[operation], source))
        rows.append(row)
    return np.asarray(rows, dtype=np.float32)


def _parse_embedding(value: object) -> np.ndarray:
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
        raise ValueError("Embedding values must be finite, non-empty vectors")
    return vector


def _embedding_matrix(dataframe: pd.DataFrame, column: str) -> np.ndarray:
    if column not in dataframe:
        raise KeyError(f"Embedding column {column!r} was not found")
    rows = [_parse_embedding(value) for value in dataframe[column]]
    dimensions = {row.size for row in rows}
    if len(dimensions) != 1:
        raise ValueError(f"Embedding vectors have inconsistent dimensions: {dimensions}")
    return np.vstack(rows)


def _select_fraction(dataframe: pd.DataFrame, fraction: float) -> pd.DataFrame:
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be greater than 0 and no greater than 1")
    accuracy = pd.to_numeric(dataframe["val_accuracy"], errors="coerce")
    if not accuracy.notna().all():
        raise ValueError("val_accuracy contains missing or non-numeric values")
    if fraction == 1:
        return dataframe.assign(_accuracy=accuracy)
    count = max(2, int(np.ceil(len(dataframe) * fraction)))
    return dataframe.assign(_accuracy=accuracy).nlargest(count, "_accuracy")


def _run_tsne(
    features: np.ndarray,
    *,
    perplexity: float,
    random_state: int,
    max_iter: int,
) -> np.ndarray:
    if features.shape[0] < 3:
        raise ValueError("At least three rows are required for t-SNE")
    effective_perplexity = min(perplexity, float(features.shape[0] - 1))
    return TSNE(
        n_components=2,
        perplexity=effective_perplexity,
        init="pca",
        learning_rate="auto",
        max_iter=max_iter,
        random_state=random_state,
    ).fit_transform(features)


def _save_visualization(
    selected: pd.DataFrame,
    coordinates: np.ndarray,
    output_directory: Path,
    name: str,
    source: str,
    output_label: str,
) -> None:
    output_directory.mkdir(parents=True, exist_ok=True)
    result = pd.DataFrame(
        {
            "arch_string": selected["arch_string"].to_numpy(),
            "val_accuracy": selected["_accuracy"].to_numpy(),
            "tsne_x": coordinates[:, 0],
            "tsne_y": coordinates[:, 1],
            "representation": source,
        }
    )
    result.to_csv(output_directory / f"nb301_{output_label}_{name}.csv", index=False)
    result.to_pickle(output_directory / f"nb301_{output_label}_{name}.pkl")

    figure, axis = plt.subplots(figsize=(11, 8))
    accuracy = result["val_accuracy"].to_numpy()
    scatter = axis.scatter(
        coordinates[:, 0],
        coordinates[:, 1],
        c=accuracy,
        cmap="viridis",
        s=22,
        alpha=0.85,
        edgecolors="none",
        vmin=float(np.percentile(accuracy, 5)),
        vmax=float(np.percentile(accuracy, 95)),
    )
    axis.set_title(f"NB301 {output_label} - {name} ({len(result):,} architectures)")
    axis.set_xlabel("t-SNE dimension 1")
    axis.set_ylabel("t-SNE dimension 2")
    figure.colorbar(scatter, ax=axis, label="Validation accuracy")
    figure.tight_layout()
    figure.savefig(
        output_directory / f"nb301_{output_label}_{name}_tsne.png",
        dpi=200,
    )
    plt.close(figure)


def visualize(
    name: str,
    *,
    perplexity: float = 15,
    random_state: int = 42,
    max_iter: int = 1000,
    fraction: float = 1.0,
    embedding_column: str = DEFAULT_EMBEDDING_COLUMN,
) -> Path:
    if name not in CORPORA:
        raise ValueError(f"Unknown corpus {name!r}; choose from {sorted(CORPORA)}")
    config = CORPORA[name]
    corpus_path = config["corpus"]
    if not corpus_path.is_file():
        raise FileNotFoundError(f"Corpus does not exist: {corpus_path}")
    dataframe = pd.read_pickle(corpus_path)
    if "arch_string" not in dataframe or "val_accuracy" not in dataframe:
        raise KeyError(f"{corpus_path} must contain arch_string and val_accuracy")
    selected = _select_fraction(dataframe, fraction)
    output_label = (
        "full"
        if fraction == 1
        else f"top_{int(round(fraction * 100))}_percent"
    )

    if name == "original":
        features = _original_matrix(selected)
        source = "architecture operation/source features"
    elif name == "one-hot":
        encoding_path = config["encoding"]
        if not encoding_path.is_file():
            raise FileNotFoundError(f"One-hot encoding does not exist: {encoding_path}")
        encoded = np.load(encoding_path)["encoding_vectors"]
        if len(encoded) != len(dataframe):
            raise ValueError("One-hot vectors are not aligned with the corpus")
        features = encoded[selected.index.to_numpy()]
        source = "stored one-hot vectors"
    else:
        features = _embedding_matrix(dataframe, embedding_column)
        features = features[selected.index.to_numpy()]
        source = f"CodeBERT ({embedding_column})"

    coordinates = _run_tsne(
        features,
        perplexity=perplexity,
        random_state=random_state,
        max_iter=max_iter,
    )
    output_directory = config["output"]
    _save_visualization(
        selected, coordinates, output_directory, name, source, output_label
    )
    return output_directory


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--corpus",
        choices=[*CORPORA, "all"],
        default="all",
        help="Corpus to visualize (default: all)",
    )
    parser.add_argument(
        "--fraction",
        type=float,
        default=1.0,
        help="Fraction of architectures to visualize; default is the full corpus",
    )
    parser.add_argument("--perplexity", type=float, default=30)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--max-iter", type=int, default=1000)
    parser.add_argument("--embedding-column", default=DEFAULT_EMBEDDING_COLUMN)
    args = parser.parse_args()

    names = list(CORPORA) if args.corpus == "all" else [args.corpus]
    for name in names:
        output_directory = visualize(
            name,
            perplexity=args.perplexity,
            random_state=args.random_state,
            max_iter=args.max_iter,
            fraction=args.fraction,
            embedding_column=args.embedding_column,
        )
        print(f"{name}: wrote {args.fraction:.0%} visualization files to {output_directory}")


if __name__ == "__main__":
    main()
