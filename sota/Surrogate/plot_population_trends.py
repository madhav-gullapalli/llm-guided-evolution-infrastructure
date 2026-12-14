"""Population trend charts for one evolution run.

Usage: .venv/bin/python sota/Surrogate/plot_population_trends.py [run_dir]
Writes into final_eval/:
  variance_by_generation.png   best vs median model each generation, mean +/- SD over 3 seeds
  tau_trend.png / gain_trend.png   best and median per generation, all islands + each island
  tau_vs_mse.png               every model, coloured by generation
"""
import glob, math, os, pickle, re, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
# optional: --trend-max N  limits only the two trend charts to generations 1..N
TREND_MAX = None
if "--trend-max" in sys.argv:
    i = sys.argv.index("--trend-max"); TREND_MAX = int(sys.argv[i + 1]); del sys.argv[i:i + 2]
RUN = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "titanic_islands_run_7687883")
OUT = os.path.join(ROOT, "final_eval")
ISLANDS = ["efficiency", "general", "ranking"]
ISLAND_COLORS = {"efficiency": "#E69F00", "general": "#56B4E9", "ranking": "#CC79A7"}
BEST_C, MED_C = "#0B5394", "#C0504D"
ORIG = dict(tau=0.415, mse=0.2754, gain=0.836)


def valid(f):
    return all(math.isfinite(x) for x in f)


# ---- per-seed results from evaluation logs ----
seeds = {}
for path in glob.glob(os.path.join(ROOT, "run_job_outputs/evaluation/slurm-*.out")):
    txt = open(path, errors="ignore").read()
    m = re.search(r"results/(\w+)_results\.txt", txt)
    if not m:
        continue
    rows = re.findall(r"Seed (\d+): tau=([-\d.]+) mse=([-\d.]+) search_gain=([-\d.]+)", txt)
    if rows:
        seeds[m.group(1)] = np.array([[float(a), float(b), float(c)] for _, a, b, c in rows])

# ---- populations per island per generation ----
pops = {}  # (island, gen) -> list of (gene, fitness)
gens = set()
for isl in ISLANDS:
    for p in glob.glob(os.path.join(RUN, f"island_llama3_naslib-{isl}", "checkpoint_gen_*.pkl")):
        g = int(re.search(r"gen_(\d+)", p).group(1))
        pop = pickle.load(open(p, "rb"))["population"]
        pops[(isl, g)] = [(ind[0], tuple(ind.fitness.values)) for ind in pop
                          if ind.fitness.valid and valid(ind.fitness.values)]
        gens.add(g)
gens = sorted(gens)
print("generations:", gens, "models with per-seed data:", len(seeds))


def best_and_median(members, key):
    s = sorted(members, key=lambda m: m[1][key], reverse=True)
    return s[0], s[len(s) // 2]


# ================= 1. variance chart =================
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for ax, (key, name) in zip(axes, [(2, "Search gain"), (0, "Kendall tau")]):
    for which, color, off in [("best", BEST_C, -0.12), ("median", MED_C, 0.12)]:
        xs, means, sds, meds = [], [], [], []
        for g in gens:
            members = sum((pops.get((i, g), []) for i in ISLANDS), [])
            if not members:
                continue
            b, m = best_and_median(members, 2)  # ranked by search gain (the fitness that matters)
            gene, fit = b if which == "best" else m
            vals = seeds[gene][:, key] if gene in seeds else np.array([fit[key]])
            # standard error of the mean: sample SD / sqrt(number of seeds)
            se = vals.std(ddof=1) / np.sqrt(len(vals)) if len(vals) > 1 else 0.0
            xs.append(g + off); means.append(vals.mean()); sds.append(se); meds.append(np.median(vals))
        lab = "Highest-ranked model" if which == "best" else "Median-ranked model"
        ax.errorbar(xs, means, yerr=sds, fmt="-o", color=color, ms=5, capsize=3, lw=1.8,
                    elinewidth=1, alpha=0.95, label=lab)
        ax.scatter(xs, meds, marker="_", s=90, color="black", lw=1.2, zorder=5,
                   label="Median of 3 seeds" if which == "best" else None)
    ax.axhline(ORIG["gain" if key == 2 else "tau"], ls="--", color="gray", lw=1)
    ax.text(gens[-1] + 0.4, ORIG["gain" if key == 2 else "tau"], "Original\nmodel", va="center", fontsize=8, color="gray")
    ax.set_xticks(gens); ax.set_xlabel("Generation"); ax.set_ylabel(name)
    ax.set_title(name + ("" if key == 2 else " (same models, ranked by search gain)"), fontsize=12); ax.grid(alpha=0.3); ax.set_xlim(gens[0] - 0.6, gens[-1] + 1.4)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.99), fontsize=9)
fig.suptitle("Best vs typical model each generation (mean of 3 seeds, bars = ± 1 standard error)", y=1.06, fontsize=13)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "variance_by_generation.png"), dpi=200, bbox_inches="tight"); plt.close(fig)


# ================= 2/3. trend charts =================
def trend(key, name, fname, base, title):
    tg = [g for g in gens if TREND_MAX is None or g <= TREND_MAX]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, which in zip(axes, ["best", "median"]):
        for isl in ISLANDS:
            ys = []
            for g in tg:
                mem = pops.get((isl, g), [])
                vals = sorted(f[key] for _, f in mem)
                ys.append((vals[-1] if which == "best" else vals[len(vals) // 2]) if vals else np.nan)
            ax.plot(tg, ys, "-o", ms=3, lw=1, alpha=0.75, color=ISLAND_COLORS[isl], label=f"{isl} island")
        ys = []
        for g in tg:
            vals = sorted(f[key] for i in ISLANDS for _, f in pops.get((i, g), []))
            ys.append(vals[-1] if which == "best" else vals[len(vals) // 2])
        ax.plot(tg, ys, "-o", lw=3, ms=6, color="black", label="All islands")
        ax.axhline(base, ls="--", color="gray", lw=1, label="Original model")
        ax.set_title(f"{'Best' if which == 'best' else 'Median'} {name} in population", fontsize=12)
        ax.set_xticks(tg); ax.set_xlabel("Generation"); ax.grid(alpha=0.3)
    axes[0].set_ylabel(name[0].upper() + name[1:])
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 0.99), fontsize=9)
    fig.suptitle(title, y=1.06, fontsize=13)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, fname), dpi=200, bbox_inches="tight"); plt.close(fig)


trend(0, "Kendall tau", "tau_trend.png", ORIG["tau"], "Kendall tau over generations (each island and all islands)")
trend(2, "search gain", "gain_trend.png", ORIG["gain"], "Search gain over generations (each island and all islands)")

# ================= 4. tau vs MSE scatter =================
first = {}
for (isl, g), mem in sorted(pops.items(), key=lambda kv: kv[0][1]):
    for gene, f in mem:
        first.setdefault(gene, (g, f))
G = np.array([v[0] for v in first.values()]); T = np.array([v[1][0] for v in first.values()])
M = np.array([v[1][1] for v in first.values()])
keep = M < 0.5  # a few broken models have MSE in the thousands; leave them off the plot
n_hidden = int((~keep).sum())
G, T, M = G[keep], T[keep], M[keep]
fig, ax = plt.subplots(figsize=(8, 6))
sc = ax.scatter(M, T, c=G, cmap="viridis", s=45, edgecolor="white", lw=0.5)
cb = fig.colorbar(sc, ax=ax, ticks=gens); cb.set_label("Generation first seen")
ax.scatter([ORIG["mse"]], [ORIG["tau"]], marker="*", s=350, color="red", edgecolor="black", zorder=5, label="Original model")
ax.set_xlabel("MSE (lower is better)"); ax.set_ylabel("Kendall tau (higher is better)")
r = np.corrcoef(M, T)[0, 1]
ax.set_title(f"Kendall tau vs MSE for every model ({len(G)} models, correlation {r:.2f})", fontsize=12)
ax.annotate("better", xy=(0.04, 0.96), xycoords="axes fraction", xytext=(0.2, 0.8),
            arrowprops=dict(arrowstyle="->", color="gray"), color="gray")
ax.legend(loc="lower left"); ax.grid(alpha=0.3)
ax.text(0.99, 0.01, f"{n_hidden} models with MSE > 0.5 not shown", transform=ax.transAxes,
        ha="right", va="bottom", fontsize=8, color="gray")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "tau_vs_mse.png"), dpi=200); plt.close(fig)
print("done")
