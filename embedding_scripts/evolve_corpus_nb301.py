"""Evolve a NAS-Bench-301 corpus using benchmark validation accuracy.

This is an offline evolutionary loop: candidate architectures are mutated or
crossed over, and offspring are evaluated by lookup in the labeled NB301
benchmark table. It does not train new neural networks.
"""

from __future__ import annotations

import argparse
import pickle
import random
import sys
from pathlib import Path
from typing import Any

import pandas as pd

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
OPS = tuple(range(7))


def _fitness(metrics: dict[str, Any]) -> float:
    accuracies = metrics.get("val_accuracies")
    if not accuracies:
        raise ValueError("Benchmark entry has no validation accuracies")
    return float(max(accuracies))


def _arch_string(compact: tuple) -> str:
    return convert_genotype_to_str(convert_compact_to_genotype(compact))


def _valid_sources(edge_index: int) -> range:
    return range(edge_index // 2 + 2)


def _mutate(
    parent: tuple[tuple[tuple[int, int], ...], tuple[tuple[int, int], ...]],
    rng: random.Random,
    mutation_rate: float,
) -> tuple[tuple[tuple[int, int], ...], tuple[tuple[int, int], ...]]:
    cells = [list(cell) for cell in parent]
    changed = False
    for cell in cells:
        for edge_index, (source, operation) in enumerate(cell):
            if rng.random() >= mutation_rate:
                continue
            changed = True
            if rng.random() < 0.5:
                choices = [value for value in OPS if value != operation]
                cell[edge_index] = (source, rng.choice(choices))
            else:
                sources = [value for value in _valid_sources(edge_index) if value != source]
                cell[edge_index] = (rng.choice(sources), operation)
    if not changed:
        cell_index = rng.randrange(2)
        edge_index = rng.randrange(8)
        source, operation = cells[cell_index][edge_index]
        if rng.random() < 0.5:
            operation = rng.choice([value for value in OPS if value != operation])
        else:
            source = rng.choice(
                [value for value in _valid_sources(edge_index) if value != source]
            )
        cells[cell_index][edge_index] = (source, operation)
    return tuple(tuple(cell) for cell in cells)


def _crossover(parent_a: tuple, parent_b: tuple, rng: random.Random) -> tuple:
    cells = []
    for cell_a, cell_b in zip(parent_a, parent_b):
        cut = rng.randrange(9)
        cells.append(tuple(cell_a[:cut] + cell_b[cut:]))
    return tuple(cells)


def _load_training_data(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Training data does not exist: {path}")
    with path.open("rb") as handle:
        data = pickle.load(handle)
    if not isinstance(data, dict):
        raise TypeError(f"Expected a dictionary in {path}")
    return data


def _load_initial_population(
    corpus_path: Path | None,
    training_data: dict,
    population_size: int,
    rng: random.Random,
) -> list[tuple]:
    if corpus_path is None:
        candidates = list(training_data)
    else:
        dataframe = pd.read_pickle(corpus_path)
        if "arch_string" not in dataframe:
            raise KeyError("Input corpus must contain arch_string")
        by_string = {_arch_string(compact): compact for compact in training_data}
        candidates = [
            by_string[arch_string]
            for arch_string in dataframe["arch_string"]
            if arch_string in by_string
        ]
        if not candidates:
            raise ValueError("Input corpus contains no architectures in the benchmark table")
    if len(candidates) < population_size:
        raise ValueError(
            f"Only {len(candidates)} valid initial architectures are available; "
            f"population size is {population_size}"
        )
    return rng.sample(candidates, population_size)


def _row(
    compact: tuple,
    metrics: dict,
    generation: int,
    parent_a: str | None,
    parent_b: str | None,
    stringifier: NB301Stringifier,
    helper_stringifier: NB301Stringifier,
) -> dict[str, Any]:
    genotype = convert_compact_to_genotype(compact)
    arch_string = convert_genotype_to_str(genotype)
    train_losses = list(metrics["train_losses"])
    val_accuracies = list(metrics["val_accuracies"])
    return {
        "arch_string": arch_string,
        "pytorch_code_exclude_helper": stringifier.stringify(genotype),
        "pytorch_code_helper": helper_stringifier.stringify(genotype),
        "runtime": float(metrics["runtime"]),
        "train_loss": float(train_losses[-1]),
        "val_accuracy": float(max(val_accuracies)),
        "final_val_accuracy": float(val_accuracies[-1]),
        "train_losses": train_losses,
        "val_accuracies": val_accuracies,
        "fitness": _fitness(metrics),
        "generation": generation,
        "parent_arch_string": parent_a,
        "second_parent_arch_string": parent_b,
    }


def evolve_corpus(
    data_path: str | Path = DEFAULT_DATA_PATH,
    output_path: str | Path = "nb301_evolved_corpus.pkl",
    input_corpus: str | Path | None = None,
    population_size: int = 100,
    generations: int = 10,
    mutation_rate: float = 0.15,
    elite_fraction: float = 0.2,
    seed: int = 42,
) -> pd.DataFrame:
    if population_size < 2 or generations < 1:
        raise ValueError("population_size must be at least 2 and generations at least 1")
    if not 0 < mutation_rate <= 1 or not 0 < elite_fraction <= 1:
        raise ValueError("mutation_rate and elite_fraction must be in (0, 1]")

    rng = random.Random(seed)
    training_data = _load_training_data(Path(data_path))
    population = _load_initial_population(
        Path(input_corpus) if input_corpus else None,
        training_data,
        population_size,
        rng,
    )
    seen = set(population)
    records: dict[tuple, tuple[int, str | None, str | None]] = {
        compact: (0, None, None) for compact in population
    }
    elite_count = max(1, round(population_size * elite_fraction))

    for generation in range(1, generations + 1):
        ranked = sorted(population, key=lambda arch: _fitness(training_data[arch]), reverse=True)
        elites = ranked[:elite_count]
        next_population = list(elites)
        attempts = 0
        while len(next_population) < population_size:
            attempts += 1
            parent_a = rng.choice(elites)
            parent_b = rng.choice(elites)
            child = _crossover(parent_a, parent_b, rng)
            child = _mutate(child, rng, mutation_rate)
            if child not in training_data or child in seen:
                # The labeled benchmark is a sparse subset of the theoretical
                # search space, so most syntactically valid mutations are not
                # evaluable. Keep the evolutionary parent selection, but draw
                # a new benchmark-valid candidate when that happens repeatedly.
                if attempts < population_size * 20:
                    continue
                available = list(set(training_data) - seen)
                if not available:
                    raise RuntimeError(
                        "The benchmark table has no unseen architectures left"
                    )
                child = rng.choice(available)
                attempts = 0
                records[child] = (generation, _arch_string(parent_a), _arch_string(parent_b))
            else:
                records[child] = (generation, _arch_string(parent_a), _arch_string(parent_b))
            if child in seen:
                continue
            seen.add(child)
            next_population.append(child)
        population = next_population

        best = _fitness(training_data[ranked[0]])
        print(f"Generation {generation}: best validation accuracy {best:.2f}")

    stringifier = NB301Stringifier(include_primitives=False)
    helper_stringifier = NB301Stringifier(include_primitives=True)
    rows = [
        _row(
            compact,
            training_data[compact],
            *records[compact],
            stringifier,
            helper_stringifier,
        )
        for compact in population
    ]
    dataframe = pd.DataFrame(rows).sort_values("fitness", ascending=False).reset_index(drop=True)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    dataframe.to_pickle(output_path)
    dataframe.to_csv(output_path.with_suffix(".csv"), index=False)
    dataframe.head(10).to_json(
        output_path.with_name(f"{output_path.stem}_sample.json"),
        orient="records",
        indent=2,
    )
    print(f"Wrote {len(dataframe)} evolved architectures to {output_path}")
    return dataframe


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evolve an NB301 corpus using benchmark validation accuracy."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--input-corpus", type=Path)
    parser.add_argument("--output", "--output_path", dest="output", type=Path, required=True)
    parser.add_argument("--population-size", type=int, default=100)
    parser.add_argument("--generations", type=int, default=10)
    parser.add_argument("--mutation-rate", type=float, default=0.15)
    parser.add_argument("--elite-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    evolve_corpus(
        data_path=args.data,
        input_corpus=args.input_corpus,
        output_path=args.output,
        population_size=args.population_size,
        generations=args.generations,
        mutation_rate=args.mutation_rate,
        elite_fraction=args.elite_fraction,
        seed=args.seed,
    )
