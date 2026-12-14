#!/usr/bin/env python3
"""Random search and local search on the NB301 ensemble, 300 evaluations each. CPU only."""
import argparse
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
parser = argparse.ArgumentParser()
parser.add_argument("--seeds", type=int, default=10)
parser.add_argument("--budget", type=int, default=300)
args = parser.parse_args()
sys.argv = sys.argv[:1]
sys.path.insert(0, str(HERE))

from naslib import utils  # noqa: E402,F401
import naslib.search_spaces  # noqa: E402,F401
from naslib.utils.nb301_scorer import NB301Scorer  # noqa: E402


def canonical(cells):
    return tuple(tuple(edge for i in range(0, 8, 2) for edge in sorted(cell[i:i + 2]))
                 for cell in cells)


def sample(rng):
    return canonical([[(s, rng.randrange(7)) for node in range(4)
                       for s in rng.sample(range(node + 2), 2)] for _ in range(2)])


def neighbors(arch):
    out = set()
    for c in range(2):
        for j in range(8):
            source, op = arch[c][j]
            sibling = arch[c][j ^ 1][0]
            edits = [(source, o) for o in range(7) if o != op]
            edits += [(s, op) for s in range(j // 2 + 2) if s not in (source, sibling)]
            for edit in edits:
                cells = [list(cell) for cell in arch]
                cells[c][j] = edit
                out.add(canonical(cells))
    return sorted(out)


def run(method, seed, scorer):
    rng, seen, log = random.Random(seed), {}, []

    def evaluate(arch):
        if arch not in seen and len(log) < args.budget:
            seen[arch] = scorer(arch)
            log.append({"generation": len(log), "true_accuracy": seen[arch]})
        return seen.get(arch, -1)

    while len(log) < args.budget:
        current = sample(rng)
        score = evaluate(current)
        improved = method == "local"
        while improved and len(log) < args.budget:
            improved = False
            options = neighbors(current)
            rng.shuffle(options)
            for option in options:
                if option in seen:
                    continue
                value = evaluate(option)
                if value > score:
                    current, score, improved = option, value, True
                    break
    return log


scorer = NB301Scorer(HERE / "nb301_converted")
for method in ("random", "local"):
    for seed in range(1, args.seeds + 1):
        out = ROOT / "final_eval" / method / str(seed)
        out.mkdir(parents=True, exist_ok=True)
        log = run(method, seed, scorer)
        (out / f"trajectory_trial_0_seed_{seed}.json").write_text(json.dumps(log))
        print(method, seed, f"{max(r['true_accuracy'] for r in log):.3f}", flush=True)
