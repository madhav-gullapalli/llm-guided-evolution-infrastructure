# USE-mode seed models (surrogate usage strategies)

All files define `SurrogateUsageOptimizer` with the same interface as `usage_bananas.py`, so they can be
used as an LLMGE seed or re-evaluated directly with `sota/Surrogate/eval.py`.

## Seeds

| File | What it is |
|---|---|
| `../usage_bananas.py` | Original BANANAS usage (refits the surrogate every 10 evaluations, k = 10) |
| `../usage_bananask1.py` | BANANAS that refits after every evaluation (k = 1). Seed for prompt v3-v5. Select with `export LLMGE_USAGE_SEED=bananask1` |

## Evolved strategies (`evolved/`)

Best strategies from the `naslib/search_efficiency_v3`-`v5` prompt groups (Llama-3.3-70B, k = 1 seed).

| File | Prompt | Note |
|---|---|---|
| `model_xXxXOUSZEOki2ZTqUpTTBpc2ejn.py` | v3 | fast; local search + uncertainty picks + 10-model ensemble |
| `model_xXxGfDWZQBUbfUI8WVopk0C6nmo.py` | v4 | balanced speed / Kendall Tau |
| `model_xXxOXzcqOON2tf8w6igZ9nbsvdo.py` | v5 | fastest |
| `model_xXx35EzcHwz2a7i9jFoKsCp4dRL.py` | v5 | best top-10% Kendall Tau |
| `model_xXxapeVmwG0BQs6pl0jD7t7aaog.py` | v5 + elite example | balanced |
| `model_xXx3lhPIS9QePtyVpGdo5lQpGau.py` | v5 + elite example | best overall Kendall Tau |

## Comparison baselines (`baselines/`)

| File | What it is |
|---|---|
| `model_baseRS.py` | Random search: every pick is a fresh random architecture (surrogate fit only for Kendall Tau logging) |
| `model_baseLS.py` | Local search: random unevaluated one-step neighbor of the best architecture so far, no surrogate |
| `model_baseNPENAS.py` | NPENAS-style: mutate the best architectures, pick the highest predicted mean (no uncertainty) |
| `model_baseSamRandom.py` | `usage_random.py` from the `analysis` branch, unchanged (random choice among BANANAS mutation candidates) |

Local search and NPENAS-style are versions of the NASLib optimizers (`naslib/optimizers/discrete/ls`, `npenas`)
written to the `SurrogateUsageOptimizer` interface. All baselines except `model_baseSamRandom.py` use k = 1.

## Results (NAS-Bench-201 CIFAR-100, 100 evaluations, 10 random warm-up, 20 fresh search seeds 20-39)

| Strategy | Evals to 99% | Reached 99% | Overall Tau | Top-10% Tau |
|---|---|---|---|---|
| Original BANANAS (k = 10) | 88.3 | 45% | 0.392 | 0.129 |
| BANANAS k = 1 | 59.5 | 85% | 0.329 | 0.142 |
| Random search | did not reach | 0% | 0.457 | 0.135 |
| Random usage (analysis branch) | 92.0 | 25% | 0.427 | 0.134 |
| Local search | 55.8 | 70% | 0.407 | 0.182 |
| NPENAS-style | 46.8 | 90% | 0.312 | 0.112 |
| v3 (XOUSZ) | 44.7 | 90% | 0.354 | 0.164 |
| v4 (GfDWZQB) | 61.4 | 80% | 0.385 | 0.146 |
| v5 (OXzcqO) | 42.8 | 95% | 0.367 | 0.170 |
| v5 (35EzcH) | 46.0 | 80% | 0.375 | 0.179 |
| v5 + elite (apeVmw) | 51.2 | 85% | 0.408 | 0.153 |
| v5 + elite (3lhPIS) | 54.5 | 80% | 0.419 | 0.146 |

## Re-evaluate a model

Copy the file into `sota/Surrogate/models/llmge_models/` (or pass `--variant_dir`), then:

```bash
uv run python sota/Surrogate/eval.py --model model_baseLS --epochs 100 --num_init 10 --seed 20 --out_tag reeval2_init10/s20
```

`--num_init` (random warm-up size, default 50) and `--out_tag` (write results to a subfolder so LLMGE fitness
files are untouched) are new `eval.py` options. `eval.py` now also logs top-10% Kendall Tau and top-10% recall.
If a model file fails to import, `eval.py` falls back to the default seed and prints
"Ignoring unusable generated variant", so check the log for that line.

## Elite reference example

`LLMGE_ELITE_EXAMPLE=1` makes `run_improved.py` pick one elite per generation with `tools.selSPEA2(population, 1)`
and add its matching code block and fitness to every mutation and crossover prompt as a reference example.
Off by default.
