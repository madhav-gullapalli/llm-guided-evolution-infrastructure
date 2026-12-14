import json

from sota.Surrogate.trajectory_plots import surrogate_data_plots


def test_empty_selected_candidate_set_skips_plots_without_raising(tmp_path):
    candidate_log = [{
        "generation": 50,
        "true_accuracy": 93.2,
        "predicted_accuracy": 93.1,
        "selected": False,
    }]
    (tmp_path / "candidate_log_trial_0_seed_242.json").write_text(
        json.dumps(candidate_log)
    )

    surrogate_data_plots(tmp_path, sel=True)
    surrogate_data_plots(tmp_path, sel=False)

    assert not (tmp_path / "surrogate_accuracy_by_gen_True.png").exists()
    assert (tmp_path / "surrogate_accuracy_by_gen_False.png").is_file()
    assert (tmp_path / "surrogate_predict_accuracy_by_gen_False.png").is_file()
    assert (tmp_path / "surrogate_true_accuracy_by_gen_False.png").is_file()


def test_candidate_plot_skips_rows_missing_prediction_values(tmp_path):
    (tmp_path / "candidate_log_trial_0_seed_242.json").write_text(
        json.dumps([{"generation": 1, "true_accuracy": 90.0, "selected": True}])
    )

    surrogate_data_plots(tmp_path, sel=False)

    assert not (tmp_path / "surrogate_accuracy_by_gen_False.png").exists()
