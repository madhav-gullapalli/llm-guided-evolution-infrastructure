import numpy as np
import json
import pickle
from pathlib import Path

from sota.Surrogate.analysis_tools.plot_model_clusters import (
    _collect_run_rows,
    _cluster,
    _flatten_features,
    _load_gene_row,
)


def test_flatten_features_retains_predictor_and_search_policy_settings():
    flattened = _flatten_features({
        "predictor_config": {"max_depth": 7, "embedding": "codebert"},
        "search_policy_config": {"acquisition": "ucb", "exploration_weight": 0.6},
        "policy_ast": {"if_count": 3},
    })

    assert flattened == {
        "predictor_config.max_depth": 7,
        "predictor_config.embedding": "codebert",
        "search_policy_config.acquisition": "ucb",
        "search_policy_config.exploration_weight": 0.6,
        "policy_ast.if_count": 3,
    }


def test_cluster_groups_similar_model_feature_vectors():
    features = np.asarray([
        [0.0, 0.1],
        [0.1, 0.0],
        [10.0, 10.1],
        [10.1, 10.0],
    ])

    labels, cluster_count, silhouette = _cluster(features, seed=3)

    assert cluster_count == 2
    assert labels[0] == labels[1]
    assert labels[2] == labels[3]
    assert labels[0] != labels[2]
    assert silhouette is not None


def test_model_cluster_rows_include_search_gain_comparison_metrics(tmp_path):
    gene = "gene-a"
    metrics_dir = tmp_path / gene / "nasbench301" / "cifar10" / "run"
    metrics_dir.mkdir(parents=True)
    (metrics_dir / "surrogate_metrics_trial_0_seed_242.json").write_text(
        """{
            "model_features": {"search_policy_config": {"acquisition": "ucb"}},
            "test_predictions": {"kendall_tau": 0.3, "mse": 0.2},
            "random_start_best_accuracy": 92.0,
            "guided_best_accuracy": 94.0,
            "guided_mean_accuracy": 93.0,
            "search_gain": 2.0,
            "base_predictor": "CustomXGBoost"
        }"""
    )

    row = _load_gene_row(gene, tmp_path, "cifar10", 242)

    assert row is not None
    assert row["random_start_best_accuracy"] == 92.0
    assert row["guided_best_accuracy"] == 94.0
    assert row["guided_mean_accuracy"] == 93.0
    assert row["search_gain"] == 2.0
    assert row["features"]["search_policy_config.acquisition"] == "ucb"


def test_cluster_rows_can_combine_runs_without_counting_a_gene_twice(tmp_path):
    run_root = tmp_path / "metrics"
    runs = [tmp_path / "run-a", tmp_path / "run-b"]
    for run_dir, genes in ((runs[0], ["gene-a"]), (runs[1], ["gene-a", "gene-b"])):
        global_data = run_dir / "global_data"
        global_data.mkdir(parents=True)
        with (global_data / "global_gen_1.pkl").open("wb") as file:
            pickle.dump({"GLOBAL_DATA": dict.fromkeys(genes, {})}, file)
        for gene in genes:
            metrics_dir = (
                run_root / gene / "nasbench301" / "cifar10" / "run"
            )
            metrics_dir.mkdir(parents=True, exist_ok=True)
            metrics_path = metrics_dir / "surrogate_metrics_trial_0_seed_242.json"
            if not metrics_path.exists():
                metrics_path.write_text(json.dumps({
                    "model_features": {"search_policy_config": {"acquisition": "ucb"}},
                    "search_gain": 0.1,
                }))

    rows, missing_features = _collect_run_rows(
        runs, run_root, "cifar10", 242
    )

    assert missing_features == 0
    assert [(row["outer_run"], row["gene"]) for row in rows] == [
        ("run-a", "gene-a"),
        ("run-b", "gene-b"),
    ]
