import json
import pickle

from sota.Surrogate.analysis_tools.plot_nb301_mode_comparison import (
    _load_run_rows,
    _summarize_by_generation,
)


def test_summarize_by_generation_returns_count_best_and_median():
    rows = [
        {"generation": 2, "kendall_tau": 0.2},
        {"generation": 2, "kendall_tau": 0.8},
        {"generation": 2, "kendall_tau": 0.4},
        {"generation": 3, "kendall_tau": 0.6},
        {"generation": 4, "kendall_tau": None},
    ]

    assert _summarize_by_generation(rows, "kendall_tau") == {
        2: (3, 0.8, 0.4),
        3: (1, 0.6, 0.6),
    }


def test_comparison_prefers_recorded_metrics_to_legacy_fitness_file(tmp_path):
    run_dir = tmp_path / "outer-run"
    global_data = run_dir / "global_data"
    global_data.mkdir(parents=True)
    with (global_data / "global_gen_1.pkl").open("wb") as file:
        pickle.dump({
            "GLOBAL_DATA_ANCESTRY": {
                "model": {"MUTATE_TYPE": ["CREATED"]},
                "gene-a": {"MUTATE_TYPE": ["CREATED", "MUTATE"]},
            }
        }, file)

    metrics_dir = (
        tmp_path / "metrics" / "gene-a" / "nasbench301" / "cifar10" / "run"
    )
    metrics_dir.mkdir(parents=True)
    (metrics_dir / "surrogate_metrics_trial_0_seed_242.json").write_text(
        json.dumps({"kendall_tau": [0.42], "mse": [0.2]})
    )
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    (results_dir / "gene-a_results.txt").write_text("0.0,0.5,0.0")

    rows = _load_run_rows(
        run_dir,
        tmp_path / "metrics",
        results_dir,
        "cifar10",
        242,
        "Predictor-only",
    )

    assert len(rows) == 1
    assert rows[0]["kendall_tau"] == 0.42
    assert rows[0]["tau_source"] == "last recorded evaluator τ"
