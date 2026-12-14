# NAS-Bench-301 co-evolution: how to run it

This branch of LLM-Guided Evolution evolves a **NAS search method** on
NAS-Bench-301 (the DARTS space, CIFAR-10). Llama 3.3 70B Instruct rewrites the
seed model `sota/Surrogate/model.py`, which holds a surrogate (XGBoost) and a
search policy (BANANAS). The LLM can change either part ("co-evolution").
Each rewritten version is scored by running a search and seeing how well it does.

Result of the 20-generation run (see `results_summary/` and `visualizations/`):

| | Search gain (3 seeds) | Final test, 10 new seeds |
|---|---|---|
| Original model (`model.py`) | 0.836 | 94.94% ± 0.11 |
| Evolved winner (gen 8, `results_summary/winning_model_gen8.py`) | **0.985** | **95.03% ± 0.07** |
| GNE-NAS (published) | – | 95.02% ± 0.11 |

---

## 1. What is *not* in this repository (large files)

Before a run, put these in place. They are too big for GitHub.

| Path | What it is | How to get it |
|---|---|---|
| `sota/Surrogate/naslib/data/nb301_full_training.pickle` (22 MB) | 11,221 trained NB-301 architectures with measured accuracy | NASLib's NB-301 data files |
| `sota/Surrogate/naslib/data/nb_models_1.0/xgb_v1.0/` | Official NAS-Bench-301 v1.0 XGBoost surrogate ensemble (10 members) | NAS-Bench-301 release (`nb_models_1.0`) |
| `embedding_scripts/Embedded_corpus/nb301_corpus_codebert_embeddings.pkl` (168 MB) | CodeBERT embeddings of the 11,221 architectures (the "surrogate corpus") | Rebuild with `embedding_scripts/generate_corpus_nb301.py`, then `embed_corpus.py`. Or point `SURROGATE_CORPUS_PATH` at an existing copy |
| `sota/Surrogate/nb301_converted/` (3.7 GB) | The NB-301 ensemble converted to `.ubj` (newer xgboost cannot read the release pickles) | **Generated** in step 3 |
| Llama 3.3 70B Instruct weights | The LLM | Set `MODEL_PATH` in `src/cfg/constants_surrogate.py` (currently points to the lab's shared storage) |

## 2. Install

Python 3.12, managed with [uv](https://docs.astral.sh/uv/):

```bash
uv sync            # creates .venv from pyproject.toml / uv.lock
```

`nasbench301` installs from the `no_gin` branch on GitHub (see `pyproject.toml`).
`ConfigSpace` is pinned to 0.4.21. `sota/Surrogate/naslib/utils/nb301_scorer.py`
works around that version's constructor bugs, so the pin is expected.

## 3. One-time NB-301 setup

Run this on a compute node, not the login node (it needs more than 4 GB of memory):

```bash
srun -t 1:00:00 --mem 32G -c 8 --pty bash
.venv/bin/python sota/Surrogate/nb301_convert.py   # -> sota/Surrogate/nb301_converted/
.venv/bin/python sota/Surrogate/nb301_setup.py     # checks the ensemble, writes the fixed test set
```

`nb301_setup.py` must print **PASS** (expected: MAE ≈ 0.17, Kendall tau ≈ 0.89
against the 11,221 trained accuracies). If it fails, do not start a run.

## 4. Start, monitor, resume, stop a run (Slurm, PACE-ICE)

```bash
sbatch server.sh 20                                   # new run, 20 generations
LLMGE_RUN_ID=<run-id> sbatch server.sh 20             # resume an existing run
touch titanic_islands_run_<run-id>/STOP               # stop after the current generation
```

- `server.sh` starts the LLM server (2× H200) and submits `island_controller.sbatch`,
  which runs `islands_wrapper.py`. That runs 3 islands (`run_improved.py`), one per
  prompt group in `templates/naslib/` (efficiency, general, ranking).
- The server restarts itself before its Slurm time limit (`LLMGE_SERVER_DEADLINE`).
- Checkpoints go to `titanic_islands_run_<run-id>/`, and per-generation data to its `global_data/`.
- Expect about 40–60 minutes per generation. A full run uses about 41 Slurm jobs
  (coe-ice allows 50), so you cannot run two at once.
- Useful environment variables: `LLMGE_POPULATION_SIZE`, `LLMGE_NUM_ISLANDS`,
  `LLMGE_PROMPT_GROUPS`, `LLMGE_EVOLUTION_MODE` (`PREDICTOR_ONLY` evolves only the
  surrogate), `LLMGE_PORT`, `LLMGE_TINY_TEST`.

List the top models of a run:

```bash
.venv/bin/python sota/Surrogate/nb301_report.py top <run-id>
```

## 5. How a model is scored

`sota/Surrogate/eval_seeds.py` runs `eval.py` on seeds 242–244 and averages:

- **Search gain**: best accuracy found in a 300-architecture search
  (50 random + 25 rounds of 10) minus the best of the 50 random starts. Measures the
  surrogate and search policy together.
- **Kendall tau / MSE**: how well the model's surrogate ranks and predicts a fixed
  set of 1,000 test architectures. Measures the surrogate only.

Selection uses NSGA-II over (tau ↑, MSE ↓, search gain ↑).
`validate_variant.py` rejects LLM code that crashes, sets random seeds, or does
not change behaviour.

## 6. Final test (10 new seeds)

```bash
sbatch final_eval.sbatch model seed_model                     # original baseline
sbatch final_eval.sbatch model_xXx<gene-id> coevolution       # an evolved model
.venv/bin/python sota/Surrogate/nb301_report.py compare "Original=seed_model" "Coevolution=coevolution"
```

## 7. Charts

Everything shown in the presentation is in `visualizations/`:

- `final_results/`: evolution progress, final test, best architecture and search method, tau/gain trends
- `search_space_clusters/`: CodeBERT + t-SNE + HDBSCAN maps of the 11,221 architectures
- `final_test_per_seed/`: per-seed diagnostics from the final test
- `earlier_runs/`: charts from earlier NB-301 runs

Scripts that regenerate them: `sota/Surrogate/plot_generations.py`, `plot_population_trends.py`,
`plot_tau_vs_gain.py`, `plot_best.py`, and `embedding_scripts/plot_cluster_report.py`.

## 8. Lessons from the last run

- The winning model's gain came from the **search policy** (UCB → Expected Improvement,
  more candidates, more parents, bigger mutations). Its surrogate stayed the simple original.
- Better surrogate ranking (tau) did **not** mean better search: the correlation was −0.54
  across models. Because NSGA-II balances all three objectives, the population drifted toward
  high tau while median search gain fell. If search gain is the goal, consider weighting it
  more heavily in selection.
- Crossover was the most reliable operator (fewest broken offspring, highest median gain).
