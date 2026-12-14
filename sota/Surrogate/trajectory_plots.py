import glob
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


_COLUMNS = ("epoch", "true_accuracy", "predicted_accuracy", "selected")
_REQUIRED_ENTRY_KEYS = {
    "generation",
    "true_accuracy",
    "predicted_accuracy",
    "selected",
}


def _read_candidate_rows(files):
    rows = []
    skipped = 0
    for path in files:
        with open(path, "r") as file:
            trial_data = json.load(file)
        if not isinstance(trial_data, list):
            raise ValueError(f"Candidate log must contain a JSON list: {path}")
        for entry in trial_data:
            if (
                not isinstance(entry, dict)
                or not _REQUIRED_ENTRY_KEYS <= entry.keys()
            ):
                skipped += 1
                continue
            try:
                epoch = float(entry["generation"])
                true_accuracy = float(entry["true_accuracy"])
                predicted_accuracy = float(entry["predicted_accuracy"])
            except (TypeError, ValueError):
                skipped += 1
                continue
            if not (
                np.isfinite(epoch)
                and np.isfinite(true_accuracy)
                and np.isfinite(predicted_accuracy)
            ):
                skipped += 1
                continue
            rows.append({
                "epoch": epoch,
                "true_accuracy": true_accuracy,
                "predicted_accuracy": predicted_accuracy,
                "selected": entry["selected"] is True
                or str(entry["selected"]).lower() == "true",
            })
    if skipped:
        print(f"Skipped {skipped} malformed candidate-log row(s).", flush=True)
    return rows


def _plot_trend(df, x, y, label):
    sns.lineplot(x=x, y=y, data=df, label=label)
    epochs = df[x].to_numpy(dtype=float)
    if np.unique(epochs).size >= 2:
        values = df[y].to_numpy(dtype=float)
        slope, intercept = np.polyfit(epochs, values, 1)
        order = np.argsort(epochs)
        plt.plot(
            epochs[order],
            slope * epochs[order] + intercept,
            color="red",
            label=f"Best Fit Line: y={slope:.6f}x + {intercept:.6f}",
        )


def surrogate_data_plots(res_dir, sel=False):
    files = sorted(glob.glob(os.path.join(res_dir, "candidate_log_trial_0_seed_*.json")))
    print(res_dir, files, flush=True)
    if not files:
        print("No candidate logs found; skipping surrogate trajectory plots.", flush=True)
        return

    data = _read_candidate_rows(files)
    if sel:
        data = [row for row in data if row["selected"]]
    if not data:
        selection = "selected " if sel else ""
        print(
            f"No valid {selection}candidate rows found; skipping surrogate "
            "trajectory plots.",
            flush=True,
        )
        return

    df = pd.DataFrame(data, columns=_COLUMNS)
    nonzero_true = df["true_accuracy"] != 0
    df["accuracy_error"] = np.nan
    df.loc[nonzero_true, "accuracy_error"] = (
        (df.loc[nonzero_true, "predicted_accuracy"]
         - df.loc[nonzero_true, "true_accuracy"]).abs()
        / df.loc[nonzero_true, "true_accuracy"].abs()
    )
    suffix = str(sel)

    plt.figure(figsize=(10, 6))
    plt.xlabel("Generation")
    plt.ylabel("Relative Accuracy Error")
    plt.title("Surrogate Accuracy Error Across Generations")
    plt.grid(True)
    if df["accuracy_error"].notna().any():
        _plot_trend(df.dropna(subset=["accuracy_error"]), "epoch", "accuracy_error", "Relative Error")
        plt.legend()
    else:
        plt.text(
            0.5, 0.5, "Relative error unavailable (true accuracy is zero)",
            ha="center", va="center", transform=plt.gca().transAxes,
        )
    plt.savefig(os.path.join(res_dir, f"surrogate_accuracy_by_gen_{suffix}.png"))
    plt.close()

    plt.figure(figsize=(10, 6))
    _plot_trend(df, "epoch", "predicted_accuracy", "Predicted Accuracy")
    plt.xlabel("Generation")
    plt.ylabel("Average Predicted Accuracy")
    plt.title("Surrogate Predicted Accuracy Across Generations")
    plt.grid(True)
    plt.legend()
    plt.savefig(os.path.join(res_dir, f"surrogate_predict_accuracy_by_gen_{suffix}.png"))
    plt.close()

    plt.figure(figsize=(10, 6))
    _plot_trend(df, "epoch", "true_accuracy", "True Accuracy")
    plt.xlabel("Generation")
    plt.ylabel("Average True Accuracy")
    plt.title("Surrogate True Accuracy Across Generations")
    plt.grid(True)
    plt.legend()
    plt.savefig(os.path.join(res_dir, f"surrogate_true_accuracy_by_gen_{suffix}.png"))
    plt.close()

    variance = (
        df.dropna(subset=["accuracy_error"])
        .groupby("epoch")["accuracy_error"]
        .var()
        .dropna()
        .reset_index()
    )
    if variance.empty:
        print(
            "Not enough candidate rows per generation to plot error variance.",
            flush=True,
        )
        return

    plt.figure(figsize=(10, 6))
    _plot_trend(variance, "epoch", "accuracy_error", "Error Variance")
    plt.xlabel("Generation")
    plt.ylabel("Variance of Relative Accuracy Error")
    plt.title("Variance of Surrogate Accuracy Error Across Generations")
    plt.grid(True)
    plt.legend()
    plt.savefig(
        os.path.join(res_dir, f"surrogate_accuracy_error_variance_by_gen_{suffix}.png")
    )
    plt.close()
