# Analysis tools for NAS-Bench-201 and NAS-Bench-301

Scripts live here so `tmp/cole_analysis_scripts/` stays a staging reference.

## Scripts

| Script | Purpose |
|---|---|
| `plot_search_trajectory.py` | Best-so-far NAS accuracy vs #architectures evaluated (`errors.json`) |
| `plot_surrogate_metrics.py` | Surrogate Kendall τ / MSE over BANANAS retrain steps |
| `plot_tsne_clusters.py` | NB201 per-gene residual analysis, or NB301 precomputed full/top-10% cluster and accuracy plots |
| `summarize_run.py` | Optional one-CSV-row-per-gene summary; supports `--search-space nasbench201|nasbench301` |
| `plot_tau_vs_accuracy.py` | τ vs best / mean accuracy of surrogate-guided picks. NB201 reads `summary.csv`; NB301 loads run artifacts directly |
| `plot_tau_trend.py` | Best / median τ per generation. NB201 reads `summary.csv`; NB301 loads run artifacts directly and groups by ancestry mutation depth, including top-10% held-out τ when predictions are available |
| `plot_model_clusters.py` | PCA cluster map of evolved NB301 surrogate/search-policy individuals, plus per-model features and cluster profiles |
| `plot_nb301_mode_comparison.py` | Compare predictor-only evolution with predictor/search-policy co-evolution by generation |
| `seed_rerun.py` | Re-evaluate a run's top genes with extra BANANAS search seeds (GPU jobs) and report mean ± std per gene |

## Summarize a run (from repo root)

```bash
UV_CACHE_DIR=$HOME/.cache/uv uv run python sota/Surrogate/analysis_tools/summarize_run.py --run surrogate_islands_run
UV_CACHE_DIR=$HOME/.cache/uv uv run python sota/Surrogate/analysis_tools/plot_tau_vs_accuracy.py --run surrogate_islands_run
UV_CACHE_DIR=$HOME/.cache/uv uv run python sota/Surrogate/analysis_tools/plot_tau_trend.py --run surrogate_islands_run
```

Writes `<run>/analysis/summary.csv` and puts the plots in the repository-root `Run visualization/` folder (`<run>_tau_vs_accuracy.png` and `<run>_tau_trend.png`). Column meanings are in the script docstring. With a fixed search seed the
random initial architectures are identical for every gene, so compare genes on the `guided_*` columns.

## Plot an NB301 islands run without a summary CSV

From the repository root, pass the outer LLM-GE run directory. The two plotters read the per-gene
metrics, fitness results, ancestry, and search trajectories directly; they do not create an
intermediate CSV:

```bash
python sota/Surrogate/analysis_tools/plot_tau_trend.py \
  --run titanic_islands_run --search-space nasbench301 --dataset cifar10 --seed 242
python sota/Surrogate/analysis_tools/plot_tau_vs_accuracy.py \
  --run titanic_islands_run --search-space nasbench301 --dataset cifar10 --seed 242
```

By default, the plots are written to the repository-root `Run visualization/` folder. New NB301 runs save compact,
per-architecture holdout labels and predictions in each metrics JSON, so the trend plot can calculate
top-10%-only Kendall τ. Historical runs without these predictions still show overall held-out τ.
Use `--output` to select a different destination.

The per-gene `plot_surrogate_metrics.py` plot also defaults to
`Run visualization/surrogate_tau_mse.png`; pass `--output` to select another path.

## Cluster evolved NB301 models by their code/configuration features

The NB301 architecture t-SNE maps above describe architectures, not the LLM-GE
individuals. To compare evolved predictor and search-policy configurations, use:

```bash
python sota/Surrogate/analysis_tools/plot_model_clusters.py \
  --run titanic_islands_run --seed 242
```

The PCA map is clustered using each gene's recorded predictor hyperparameters,
search-policy settings, and optimizer-code AST features. It writes the map, a
per-gene feature table, and per-cluster feature profiles under the repository-root
`Run visualization/` folder. This requires metrics produced by the current
`eval.py`; older evaluations without `model_features` are skipped with a warning.

The updated evaluator evolves `SurrogateUsageOptimizer` and its predictor together.
It uses validation-half ranking τ/MSE and search gain over the shared random start
as outer fitness. The other fixed holdout half is reserved for reporting. Because
this changes the fitness schema, start a new outer run; do not resume pre-change
checkpoints.

## Compare predictor-only and co-evolution runs

Pass the two outer run directories. The plot shows best and median all-architecture
held-out Kendall τ and top-10% τ by the generation each gene was first recorded.
It also writes the per-gene metric data beside the plot:

```bash
python sota/Surrogate/analysis_tools/plot_nb301_mode_comparison.py \
  --predictor-only-run titanic_predictor_only_run \
  --coevolution-run titanic_coevolution_run \
  --seed 242
```

By default, the outputs are written to `Run visualization/nb301_mode_comparison.png`
and `Run visualization/nb301_mode_comparison.csv`. For a controlled comparison,
the runs should use the same search seed, evaluation budget, dataset, and held-out
architectures. The plot labels the source of each τ in the CSV because historical
runs may only have saved fitness or validation metrics rather than independent
report-holdout predictions.

## Validate an NB301 surrogate before evolution

Run the fixed-surrogate smoke check from the repository root before submitting a full search:

```bash
python sota/Surrogate/eval.py --smoke
```

It trains the configured predictor on 500 labeled architectures, evaluates against the fixed
1,000-architecture holdout, and compares ranking/MSE with random and mean baselines. The command
exits non-zero if the surrogate does not beat both gates. Use `--smoke-train-size` and
`--smoke-random-trials` to adjust the check.

The NB301 cluster graphs use the saved clustered t-SNE coordinates and validation-accuracy
summaries, without recomputing embeddings or writing a CSV:

```bash
python sota/Surrogate/analysis_tools/plot_tsne_clusters.py \
  --space nasbench301 --cluster-scope both
```

By default, the full and top-10% cluster maps and mean-accuracy comparisons are written under
`sota/Surrogate/analysis_tools/nb301_clusters/`. The accuracy comparisons report corpus-level
validation accuracy, not the performance of architectures selected in a particular run.

`top10_tau` is Kendall τ on only the truly best 10% of the held-out test architectures, which is what BANANAS
needs to get right. `param_count_tau` / `param_count_top10_tau` score a no-learning baseline that ranks
architectures by parameter count; a gene below them learned nothing beyond "bigger is better".

## Check scores across search seeds (GPU jobs)

```bash
uv run python sota/Surrogate/analysis_tools/seed_rerun.py submit --run surrogate_islands_run --top 5 --seeds 1 2
# after the seedRerun jobs finish:
uv run python sota/Surrogate/analysis_tools/seed_rerun.py collect --run surrogate_islands_run
```

Evaluates copies named `<gene>__seed<N>` (in `models/seed_reruns/`), so the evolution's own results are never
overwritten. Each job uses one GPU for up to 30 minutes; don't submit while an evolution run is active.
`collect` writes `<run>/analysis/seed_reruns.csv`.

## Typical run (from repo root)

```bash
UV_CACHE_DIR=$HOME/.cache/uv uv run --with numpy --with scikit-learn --with matplotlib --with scipy --with pandas --with seaborn \
  python sota/Surrogate/analysis_tools/plot_search_trajectory.py \
  --genes seed:seed_mlp \
          xXxG6eiSkPigHllPGknB63fm57V:best \
          xXxKQwdEO2RqgA5YJT4nfGbLzuo:bad_pca \
  --seed 242

UV_CACHE_DIR=$HOME/.cache/uv uv run --with numpy --with scikit-learn --with matplotlib --with scipy --with pandas --with seaborn \
  python sota/Surrogate/analysis_tools/plot_surrogate_metrics.py \
  --genes seed:seed_mlp \
          xXxG6eiSkPigHllPGknB63fm57V:best \
          xXxKQwdEO2RqgA5YJT4nfGbLzuo:bad_pca \
  --seed 242

UV_CACHE_DIR=$HOME/.cache/uv uv run --with numpy --with scikit-learn --with matplotlib --with scipy --with pandas --with seaborn \
  python sota/Surrogate/analysis_tools/plot_tsne_clusters.py \
  --gene xXxG6eiSkPigHllPGknB63fm57V
```

For NB301 per-gene BANANAS plots, pass `--space nasbench301` to `plot_search_trajectory.py`
or `plot_surrogate_metrics.py`; their default run root and dataset become `run_nb301/` and
`cifar10`. Outputs default to `sota/Surrogate/results/analysis_tools/`.
