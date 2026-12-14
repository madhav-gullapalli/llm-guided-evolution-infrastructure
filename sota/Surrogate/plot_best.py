#!/usr/bin/env python3
"""Draw the best architecture's two cells and the evolved search settings."""
import re
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parents[2] / "final_eval"
ARCH = ("normal[sep_conv_5x5:0;sep_conv_5x5:1;skip_connect:0;skip_connect:1;sep_conv_5x5:1;"
        "sep_conv_5x5:3;sep_conv_3x3:0;sep_conv_3x3:3]|reduce[max_pool_3x3:0;sep_conv_5x5:1;"
        "max_pool_3x3:0;dil_conv_5x5:2;sep_conv_5x5:0;sep_conv_5x5:1;sep_conv_5x5:0;sep_conv_5x5:1]")
STYLE = {"sep_conv": ("#1f5fbf", "sep conv"), "dil_conv": ("#1e9e6a", "dil conv"),
         "skip_connect": ("#7a7a7a", "skip"), "max_pool": ("#e0701b", "max pool"),
         "avg_pool": ("#c9a100", "avg pool")}


def cell_dot(name, title, edges):
    lines = [f'subgraph cluster_{name} {{ label="{title}"; fontsize=22; fontname="Helvetica-Bold";',
             'color="#cccccc"; style=rounded; margin=18;']
    lines += [f'{name}_in0 [label="Input from\\n2 cells back", shape=box, style="rounded,filled", fillcolor="#eeeeee"];',
              f'{name}_in1 [label="Input from\\nprevious cell", shape=box, style="rounded,filled", fillcolor="#eeeeee"];',
              f'{name}_out [label="Output\\n(joins nodes 0-3)", shape=box, style="rounded,filled", fillcolor="#eeeeee"];']
    for node in range(4):
        lines.append(f'{name}_{node} [label="{node}", shape=circle, style=filled, fillcolor="#dbe7f7", width=0.55];')
        lines.append(f'{name}_{node} -> {name}_out [color="#bbbbbb", style=dashed, arrowsize=0.6];')
    for index, (op, source) in enumerate(edges):
        key = next(k for k in STYLE if op.startswith(k))
        color, word = STYLE[key]
        size = re.search(r"\d+x\d+", op)
        label = f"{word} {size.group().replace('x', '×')}" if size and key != "skip_connect" else word
        src = f"{name}_in{source}" if source < 2 else f"{name}_{source - 2}"
        lines.append(f'{src} -> {name}_{index // 2} [label=" {label} ", color="{color}", '
                     f'fontcolor="{color}", penwidth=2.6, fontname="Helvetica-Bold"];')
    return lines + ["}"]


cells = dict(re.findall(r"(\w+)\[(.*?)\]", ARCH))
parts = []
for name, title in (("normal", "Normal cell: 6 sep convs, 2 skips, no pooling"),
                    ("reduce", "Reduction cell: 5 sep convs, 2 max pools, 1 dil conv")):
    edges = [(op, int(src)) for op, src in (e.split(":") for e in cells[name].split(";"))]
    dot = ['digraph G { rankdir=LR; bgcolor=white; nodesep=0.55; ranksep=1.5;',
           'node [fontname="Helvetica", fontsize=15]; edge [fontname="Helvetica", fontsize=14];']
    dot += cell_dot(name, title, edges) + ["}"]
    path = OUT / f".cell_{name}.png"
    subprocess.run(["dot", "-Tpng", "-Gdpi=170", "-o", path], input="\n".join(dot),
                   text=True, check=True)
    parts.append(plt.imread(path))
    path.unlink()
width = max(p.shape[1] for p in parts)
height = sum(p.shape[0] for p in parts)
figure = plt.figure(figsize=(width / 170, height / 170 + 0.8))
top = 1 - 0.8 / (height / 170 + 0.8)
figure.suptitle("Best architecture found: 95.15% (NB301-predicted accuracy)", fontsize=20, y=0.995)
y = top
for part in parts:
    share = part.shape[0] / height * top
    axis = figure.add_axes([0, y - share, part.shape[1] / width, share])
    axis.imshow(part)
    axis.axis("off")
    y -= share
figure.savefig(OUT / "best_architecture.png", dpi=170, facecolor="white")
plt.close(figure)

rows = [("How candidates are ranked", "UCB", "Expected Improvement (EI)"),
        ("EI temperature", "5.0", "3.0"),
        ("Candidates scored per round", "200", "300"),
        ("Top architectures used as parents", "10", "15"),
        ("Max changes per new candidate", "2", "3"),
        ("Surrogate (XGBoost depth, rounds)", "6, 500", "6, 500 (unchanged)")]
results = [("Search gain (3 seeds)", "0.836", "0.985"),
           ("Final test accuracy (10 seeds)", "94.94%", "95.03%")]
figure, axis = plt.subplots(figsize=(13, 6.2))
axis.axis("off")
y, step = 0.93, 0.094
for x, text, align in ((0.0, "Setting", "left"), (0.52, "Original", "center"), (0.8, "Evolved", "center")):
    axis.text(x, y, text, fontsize=16, fontweight="bold", ha=align, color="#222222")
axis.plot([0, 1], [y - 0.03, y - 0.03], color="#222222", lw=1.2)
for group, block in (("search", rows), ("results", results)):
    for label, before, after in block:
        y -= step
        changed = before != after.split(" ")[0] and "unchanged" not in after
        if group == "results":
            changed = True
        axis.text(0.0, y, label, fontsize=15, color="#222222", va="center")
        axis.text(0.52, y, before, fontsize=15, color="#666666", ha="center", va="center")
        axis.text(0.8, y, after, fontsize=15, ha="center", va="center",
                  color="#1f5fbf" if changed else "#666666",
                  fontweight="bold" if changed else "normal")
        axis.plot([0, 1], [y - step / 2, y - step / 2], color="#e5e5e5", lw=0.8)
    if group == "search":
        y -= step * 0.35
        axis.plot([0, 1], [y - step / 2 + 0.01, y - step / 2 + 0.01], color="#222222", lw=1.2)
axis.set(xlim=(-0.01, 1.01), ylim=(y - step, 1.0))
axis.set_title("Best search method found: the gain came from the search policy",
               fontsize=18, loc="left", pad=12)
figure.savefig(OUT / "best_search_method.png", dpi=170, bbox_inches="tight", facecolor="white")
print("Saved", OUT / "best_architecture.png", OUT / "best_search_method.png")

# ---- same table with a GNE-NAS column (only its published result is known) ----
rows3 = [("How candidates are ranked", "UCB", "Expected Improvement", "—"),
         ("EI temperature", "5.0 (unused)", "3.0", "—"),
         ("Candidates scored per round", "200", "300", "—"),
         ("Top architectures used as parents", "10", "15", "—"),
         ("Max changes per new candidate", "2", "3", "—"),
         ("Surrogate (XGBoost depth, rounds)", "6, 500", "6, 500 (same)", "—")]
results3 = [("Search gain (3 seeds)", "0.836", "0.985", "—"),
            ("Final test accuracy (10 seeds)", "94.94% ± 0.11", "95.03% ± 0.07", "95.02% ± 0.11")]
cols = (0.0, 0.47, 0.69, 0.91)
figure, axis = plt.subplots(figsize=(15, 6.6))
axis.axis("off")
y = 0.93
for x, text, align in zip(cols, ("Setting", "Original", "Evolved (ours)", "GNE-NAS (paper)"),
                          ("left", "center", "center", "center")):
    axis.text(x, y, text, fontsize=16, fontweight="bold", ha=align, color="#222222")
axis.plot([0, 1], [y - 0.03, y - 0.03], color="#222222", lw=1.2)
for group, block in (("search", rows3), ("results", results3)):
    for label, before, after, gne in block:
        y -= step
        changed = group == "results" or (before.split(" ")[0] != after.split(" ")[0])
        axis.text(cols[0], y, label, fontsize=15, color="#222222", va="center")
        axis.text(cols[1], y, before, fontsize=15, color="#666666", ha="center", va="center")
        axis.text(cols[2], y, after, fontsize=15, ha="center", va="center",
                  color="#1f5fbf" if changed else "#666666", fontweight="bold" if changed else "normal")
        axis.text(cols[3], y, gne, fontsize=15, ha="center", va="center",
                  color="#2e7d32" if gne != "—" else "#aaaaaa",
                  fontweight="bold" if gne != "—" else "normal")
        axis.plot([0, 1], [y - step / 2, y - step / 2], color="#e5e5e5", lw=0.8)
    if group == "search":
        y -= step * 0.35
        axis.plot([0, 1], [y - step / 2 + 0.01, y - step / 2 + 0.01], color="#222222", lw=1.2)
axis.text(0.0, y - step * 0.9, "± = standard deviation across seeds.  GNE-NAS: published NB-301 result; "
          "its settings are a different method and are not shown.", fontsize=11, color="#777777", va="center")
axis.set(xlim=(-0.01, 1.01), ylim=(y - step * 1.3, 1.0))
axis.set_title("Evolved search matches GNE-NAS accuracy with lower variance",
               fontsize=18, loc="left", pad=12)
figure.savefig(OUT / "best_search_method_vs_gne.png", dpi=170, bbox_inches="tight", facecolor="white")
print("Saved", OUT / "best_search_method_vs_gne.png")
