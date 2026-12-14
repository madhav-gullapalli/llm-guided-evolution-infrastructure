#!/usr/bin/env python3
"""Score one model on several seeds and write the average.

  python sota/Surrogate/eval_seeds.py --model model_xXx... [eval.py options]

One seed is mostly luck: changing nothing but a random seed moved the search
gain by 0.16. On a CPU job the seeds run side by side, each with its own share
of the cores. On a GPU they run one after another, as sharing it is slower.

LLMGE_EVAL_SEEDS overrides the seeds; keep them apart from the 1-10 that
final_eval.sbatch uses, so the final test stays independent.
"""
import math
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    args = sys.argv[1:]
    model = args[args.index("--model") + 1]
    gene = model.split("model_")[1] if "model_" in model else "seed"
    seeds = [int(s) for s in os.getenv("LLMGE_EVAL_SEEDS", "242,243,244").split(",")]
    if len(set(seeds)) != len(seeds):
        raise SystemExit("LLMGE_EVAL_SEEDS contains a repeated seed")
    results = Path(os.getenv("SURROGATE_RESULTS_DIR") or HERE / "results")
    results.mkdir(parents=True, exist_ok=True)
    target = results / f"{gene}_results.txt"
    target.unlink(missing_ok=True)

    scores = []
    with tempfile.TemporaryDirectory(prefix=f".{gene}_", dir=results) as scratch:
        def evaluate(seed):
            folder = Path(scratch) / str(seed)
            folder.mkdir()
            # Captured, because eval.py prints the "done" marker that
            # run_improved.py looks for after every seed.
            return folder, subprocess.run(
                [sys.executable, str(HERE / "eval.py"), *args, "--seed", str(seed)],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                errors="replace",
                env={**os.environ, **shared, "SURROGATE_RESULTS_DIR": str(folder)})

        cores = int(os.getenv("SLURM_CPUS_PER_TASK", "0"))
        on_gpu = os.getenv("CUDA_VISIBLE_DEVICES", "") not in ("", "NoDevFiles", "-1")
        parallel = not on_gpu and cores >= 2 * len(seeds)
        # Without this every seed would start one thread per core.
        shared = {}
        if parallel:
            share = str(cores // len(seeds))
            shared = {"SLURM_CPUS_PER_TASK": share, "OMP_NUM_THREADS": share,
                      "MKL_NUM_THREADS": share, "CUDA_VISIBLE_DEVICES": "",
                      # Overrides a model's own "nthread"; too many threads
                      # make it several times slower.
                      "OMP_THREAD_LIMIT": share, "OMP_WAIT_POLICY": "PASSIVE"}
        with ThreadPoolExecutor(len(seeds) if parallel else 1) as pool:
            runs = list(pool.map(evaluate, seeds))

        for seed, (folder, run) in zip(seeds, runs):
            if run.returncode:
                print(f"Seed {seed} exited with status {run.returncode}:\n"
                      + run.stdout[-6000:], flush=True)
                raise SystemExit(1)
            values = [float(v) for v in
                      (folder / f"{gene}_results.txt").read_text().split(",")]
            if len(values) != 3 or not all(map(math.isfinite, values)):
                raise SystemExit(f"Seed {seed} gave unusable scores: {values}")
            scores.append(values)
            print(f"Seed {seed}: tau={values[0]:.4f} mse={values[1]:.4f} "
                  f"search_gain={values[2]:.4f}", flush=True)

    average = [sum(column) / len(scores) for column in zip(*scores)]
    temporary = target.with_suffix(".tmp")
    temporary.write_text(",".join(map(str, average)))
    os.replace(temporary, target)
    print(f"Average of {len(seeds)} seeds: tau={average[0]:.4f} mse={average[1]:.4f} "
          f"search_gain={average[2]:.4f}\nResults written to {target}\njob done", flush=True)


if __name__ == "__main__":
    main()
