"""Generate a NAS-Bench-301 architecture corpus.

The input data is NASLib's ``nb301_full_training.pickle`` table.  Its keys are
compact NB301 genotypes and its values contain the training curves and runtime
for each architecture.
"""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import pandas as pd
from tqdm import tqdm


SCRIPT_DIR = Path(__file__).resolve().parent
REPOSITORY_ROOT = SCRIPT_DIR.parent
SURROGATE_ROOT = REPOSITORY_ROOT / "sota" / "Surrogate"
if str(SURROGATE_ROOT) not in sys.path:
    sys.path.insert(0, str(SURROGATE_ROOT))

from naslib.predictors.llm_enhanced_301 import NB301Stringifier
from naslib.search_spaces.nasbench301.conversions import (
    convert_compact_to_genotype,
    convert_genotype_to_str,
)


DEFAULT_DATA_PATH = (
    SURROGATE_ROOT / "naslib" / "data" / "nb301_full_training.pickle"
)


def _last_value(values: Sequence[float], name: str, arch_string: str) -> float:
    if not values:
        raise ValueError(f"Architecture {arch_string} has an empty {name} curve")
    return float(values[-1])


def _metrics_for_architecture(
    metrics: Mapping[str, Any], arch_string: str
) -> dict[str, Any]:
    if not isinstance(metrics, Mapping):
        raise TypeError(
            f"Expected metrics for architecture {arch_string} to be a mapping, "
            f"found {type(metrics).__name__}"
        )

    required = ("runtime", "train_losses", "val_accuracies")
    missing = [key for key in required if key not in metrics]
    if missing:
        raise KeyError(
            f"Architecture {arch_string} is missing metric(s): {', '.join(missing)}"
        )

    train_losses = metrics["train_losses"]
    val_accuracies = metrics["val_accuracies"]
    if not isinstance(train_losses, Sequence) or isinstance(
        train_losses, (str, bytes)
    ):
        raise TypeError(
            f"Expected train_losses for architecture {arch_string} to be a sequence"
        )
    if not isinstance(val_accuracies, Sequence) or isinstance(
        val_accuracies, (str, bytes)
    ):
        raise TypeError(
            f"Expected val_accuracies for architecture {arch_string} to be a sequence"
        )
    if not train_losses or not val_accuracies:
        raise ValueError(f"Architecture {arch_string} has an empty training curve")

    return {
        "runtime": float(metrics["runtime"]),
        "train_loss": _last_value(train_losses, "train_losses", arch_string),
        "val_accuracy": float(max(val_accuracies)),
        "final_val_accuracy": _last_value(
            val_accuracies, "val_accuracies", arch_string
        ),
        "train_losses": list(train_losses),
        "val_accuracies": list(val_accuracies),
    }


def generate_corpus(
    data_path: str | Path = DEFAULT_DATA_PATH,
    output_path: str | Path = "nb301_corpus.pkl",
    include_training_curves: bool = True,
) -> pd.DataFrame:
    """Generate and save a corpus containing all architectures in ``data_path``."""
    data_path = Path(data_path)
    output_path = Path(output_path)

    if not data_path.is_file():
        raise FileNotFoundError(f"Training data does not exist: {data_path}")
    with data_path.open("rb") as handle:
        training_data = pickle.load(handle)
    if not isinstance(training_data, dict):
        raise TypeError(
            f"Expected a dictionary in {data_path}, found {type(training_data).__name__}"
        )

    stringifier = NB301Stringifier(include_primitives=False)
    stringifier_with_primitives = NB301Stringifier(include_primitives=True)
    rows = []

    for compact, metrics in tqdm(
        training_data.items(),
        total=len(training_data),
        desc="Processing NB301 architectures",
    ):
        genotype = convert_compact_to_genotype(compact)
        arch_string = convert_genotype_to_str(genotype)
        row = {
            "arch_string": arch_string,
            "pytorch_code_exclude_helper": stringifier.stringify(genotype),
            "pytorch_code_helper": stringifier_with_primitives.stringify(
                genotype
            ),
        }
        row.update(_metrics_for_architecture(metrics, arch_string))
        if not include_training_curves:
            row.pop("train_losses")
            row.pop("val_accuracies")
        rows.append(row)

    dataframe = pd.DataFrame(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    dataframe.to_pickle(output_path)
    dataframe.to_csv(output_path.with_suffix(".csv"), index=False)
    dataframe.head(10).to_json(
        output_path.with_name(f"{output_path.stem}_sample.json"),
        orient="records",
        indent=2,
    )

    print(f"Wrote {len(dataframe)} architectures to {output_path}")
    print(f"DataFrame shape: {dataframe.shape}")
    return dataframe


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a NAS-Bench-301 corpus with code and benchmark metrics."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA_PATH,
        help="Path to nb301_full_training.pickle.",
    )
    parser.add_argument(
        "--output",
        "--output_path",
        dest="output",
        type=Path,
        required=True,
        help="Path to the output pickle file.",
    )
    parser.add_argument(
        "--include-training-curves",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Include train_losses and val_accuracies columns.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    generate_corpus(
        data_path=args.data,
        output_path=args.output,
        include_training_curves=args.include_training_curves,
    )
