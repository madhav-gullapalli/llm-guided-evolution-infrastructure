"""Draw the NB301 t-SNE maps and the cluster ranking from the saved clusters.

  python embedding_scripts/plot_cluster_report.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import t as student_t

HERE = Path(__file__).parent / "Embedded_corpus" / "visualizations"
GREEN, RED, BLUE, INK = "#2e8b3d", "#c8372d", "#5580b0", "#222222"
PALETTE = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b",
           "#e377c2", "#17becf", "#b8a500", "#1a2f6b"]
plt.rcParams.update({"font.size": 12, "axes.titlesize": 16, "axes.labelsize": 13,
                     "axes.edgecolor": "#555555", "text.color": INK})

data = pd.read_csv(HERE / "nb301_full_embedded_clustered.csv")
xy = data[["tsne_x", "tsne_y"]].to_numpy()
accuracy = data["val_accuracy"].to_numpy()
label = data["cluster"].to_numpy()
stats = (data[data.cluster >= 0].groupby("cluster")["val_accuracy"]
         .agg(["mean", "std", "count", "max"]).sort_values("mean"))
best, worst = stats.index[-1], stats.index[0]
clusters = sorted(stats.index)
trees = {c: cKDTree(xy[label == c]) for c in clusters}


def cluster_colors():
    """Reuse ten strong colors, keeping neighboring clusters different."""
    gap = {c: {d: trees[c].query(xy[label == d])[0].min() for d in clusters if d != c}
           for c in clusters}
    chosen = {}
    for c in sorted(clusters, key=lambda c: sorted(gap[c].values())[:6]):
        used = [min([gap[c][d] for d in chosen if chosen[d] == k], default=1e3)
                for k in range(len(PALETTE))]
        uses = [list(chosen.values()).count(k) for k in range(len(PALETTE))]
        # Farthest same-colored cluster wins; break ties toward rarer colors.
        chosen[c] = max(range(len(PALETTE)), key=lambda k: (min(used[k], 60), -uses[k]))
    return {c: PALETTE[k] for c, k in chosen.items()}


def label_spot(c):
    """A crowded point of the cluster, so the number always sits on it."""
    points = xy[label == c]
    crowd = np.array([len(n) for n in trees[c].query_ball_point(points, 9)])
    busy = points[crowd >= crowd.max() * 0.85]
    return busy[np.argmin(((busy - busy.mean(0)) ** 2).sum(1))]


def frame(axis, title):
    axis.set(title=title, xlabel="t-SNE dimension 1", ylabel="t-SNE dimension 2",
             xlim=(-110, 110), ylim=(-113, 108), aspect="equal")
    axis.set_xticks(range(-100, 101, 50))
    axis.set_yticks(range(-100, 101, 50))


def accuracy_map(figure, axis):
    order = np.random.default_rng(0).permutation(len(xy))
    dots = axis.scatter(*xy[order].T, c=accuracy[order], cmap="viridis", vmin=92,
                        vmax=94, s=13, linewidths=0, alpha=0.9)
    bar = figure.colorbar(dots, ax=axis, extend="both", fraction=0.043, pad=0.02,
                          ticks=[92, 92.5, 93, 93.5, 94])
    bar.set_label("Validation accuracy (%)")
    frame(axis, f"NB301 architectures by accuracy ({len(xy):,} architectures)")


def cluster_map(axis):
    noise = label == -1
    axis.scatter(*xy[noise].T, color="#b5b5b5", s=9, linewidths=0)
    colors = cluster_colors()
    for c in clusters:
        axis.scatter(*xy[label == c].T, color=colors[c], s=13, linewidths=0, alpha=0.85)
    for c in clusters:
        fill = {best: GREEN, worst: RED}.get(c)
        axis.annotate(str(c), label_spot(c), ha="center", va="center", fontsize=11,
                      fontweight="bold", color="white" if fill else INK, zorder=5,
                      bbox={"boxstyle": "round,pad=0.22", "facecolor": fill or "white",
                            "edgecolor": "#555555", "linewidth": 0.8})
    frame(axis, f"NB301 HDBSCAN clusters ({len(clusters)} clusters)")
    axis.text(0.015, 0.015, f"Green label: best average    Red label: worst average\n"
              f"Gray dots: {noise.sum()} architectures in no cluster    Colors repeat",
              transform=axis.transAxes, fontsize=10.5, va="bottom")


figure, axes = plt.subplots(1, 2, figsize=(21, 10), layout="constrained")
accuracy_map(figure, axes[0])
cluster_map(axes[1])
figure.savefig(HERE / "nb301_cluster_maps.png", dpi=160, facecolor="white")

overall = accuracy.mean()
margin = student_t.ppf(0.975, stats["count"] - 1) * stats["std"] / np.sqrt(stats["count"])
figure, axis = plt.subplots(figsize=(13, 14), layout="constrained")
rows = np.arange(len(stats))
difference = stats["mean"] - overall
axis.barh(rows, difference, height=0.74, xerr=margin, ecolor="#333333",
          error_kw={"elinewidth": 1, "capsize": 2},
          color=[{best: GREEN, worst: RED}.get(c, BLUE) for c in stats.index])
axis.axvline(0, color=INK, linewidth=1.2)
for y, c in enumerate(stats.index):
    right = difference[c] >= 0
    edge = difference[c] + (margin[c] if right else -margin[c])
    axis.text(edge + (0.02 if right else -0.02), y, f"{stats['mean'][c]:.2f}%",
              va="center", ha="left" if right else "right", fontsize=10.5,
              fontweight="bold" if c in (best, worst) else "normal")
axis.set_yticks(rows, stats.index)
axis.set(ylim=(-0.7, len(stats) - 0.3), xlim=(-1.65, 0.95), ylabel="Cluster number",
         xlabel=f"Difference from the average of all {len(xy):,} architectures, "
                f"{overall:.2f}% (accuracy points)")
axis.xaxis.set_major_formatter(lambda v, _: f"{v:+.2f}" if v else "0")
axis.grid(axis="x", color="#dddddd", linewidth=0.8)
axis.set_axisbelow(True)
axis.spines[["top", "right"]].set_visible(False)
axis.set_title(f"NB301 clusters by average accuracy (best: {best}, worst: {worst})", pad=14)
axis.text(0.98, 0.03, "Numbers at bar ends: average validation accuracy\n"
          "Thin black lines: 95% confidence interval", transform=axis.transAxes,
          ha="right", va="bottom", fontsize=11)
figure.savefig(HERE / "nb301_cluster_ranking.png", dpi=150, facecolor="white")
print(stats.assign(margin=margin).iloc[::-1].head(6).round(3))
