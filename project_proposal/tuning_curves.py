"""
Draw the cross-validation tuning curves (report Figure 2) and print the
tuning summaries quoted in the Methodology section.

Run from the repo root AFTER methodology.py has written results_dt.csv,
results_sm.csv and results_nb.csv:

    python3 project_proposal/tuning_curves.py

Output: plots/tuning_curves.png
"""
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # save to file without opening a window
import matplotlib.pyplot as plt

dt = pd.read_csv("results_dt.csv")
sm = pd.read_csv("results_sm.csv")
nb = pd.read_csv("results_nb.csv")

# Best configuration per family (same rule as methodology.py: highest mean macro-F1)
best_dt = dt.loc[dt["avg_f1"].idxmax()]
best_sm = sm.loc[sm["avg_f1"].idxmax()]
best_nb = nb.loc[nb["avg_f1"].idxmax()]

# For the tree and softmax, keep the best row at each value of the plotted
# hyperparameter (best over the other settings at that value).
dt_curve = dt.loc[dt.groupby("max_depth")["avg_f1"].idxmax()].sort_values("max_depth")
sm_curve = sm.loc[sm.groupby("C")["avg_f1"].idxmax()].sort_values("C")
nb_curve = nb.sort_values("alpha")

# ---------- Summaries quoted in the report ----------
print("Best settings (mean CV macro-F1 +/- SD across 5 folds):")
print(f"  Tree:    {best_dt['criterion']}, depth {int(best_dt['max_depth'])}, "
      f"split {int(best_dt['min_samples_split'])}, leaf {int(best_dt['min_samples_leaf'])}: "
      f"{best_dt['avg_f1']:.3f} +/- {best_dt['std_f1']:.3f}")
print(f"  Softmax: C={best_sm['C']}: {best_sm['avg_f1']:.3f} +/- {best_sm['std_f1']:.3f}")
print(f"  NB:      alpha={best_nb['alpha']}: {best_nb['avg_f1']:.3f} +/- {best_nb['std_f1']:.3f}")

print("\nTree: best macro-F1 at each max_depth")
print(dt.groupby("max_depth")["avg_f1"].max().round(3).to_string())
print("\nTree: best macro-F1 by criterion")
print(dt.groupby("criterion")["avg_f1"].max().round(3).to_string())
print("\nTree: best macro-F1 by min_samples_leaf")
print(dt.groupby("min_samples_leaf")["avg_f1"].max().round(3).to_string())
print("\nTree: best macro-F1 by min_samples_split")
print(dt.groupby("min_samples_split")["avg_f1"].max().round(3).to_string())

print("\nSoftmax: best macro-F1 at each C")
print(sm.groupby("C")["avg_f1"].max().round(3).to_string())
spread_iter = sm.groupby("C")["avg_f1"].agg(lambda s: s.max() - s.min()).max()
print(f"Largest change from max_iter at any C: {spread_iter:.4f}")
flat = sm_curve[(sm_curve["C"] >= 0.4) & (sm_curve["C"] <= 1.5)]["avg_f1"]
print(f"Spread of macro-F1 for C in [0.4, 1.5]: {flat.max() - flat.min():.3f}")

print("\nNaive Bayes: macro-F1 at each alpha")
print(nb.set_index("alpha")["avg_f1"].round(3).to_string())
flat = nb_curve[(nb_curve["alpha"] >= 0.5) & (nb_curve["alpha"] <= 0.7)]["avg_f1"]
print(f"Spread of macro-F1 for alpha in [0.5, 0.7]: {flat.max() - flat.min():.3f}")

# ---------- Figure ----------
BLUE, TEXT, TEXT2, GRID = "#257de0", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT,
                     "xtick.color": TEXT2, "ytick.color": TEXT2})

panels = [
    (dt_curve, "max_depth", "Decision tree: max depth\n(best over other settings)", False, best_dt["max_depth"]),
    (sm_curve, "C", "Softmax: C (inverse L2 strength)", True, best_sm["C"]),
    (nb_curve, "alpha", "Naive Bayes: smoothing $\\alpha$", True, best_nb["alpha"]),
]

fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.3))
for ax, (d, x, title, log_x, best) in zip(axes, panels):
    # Band: +/- 1 SD across the 5 folds; line: mean macro-F1
    ax.fill_between(d[x], d["avg_f1"] - d["std_f1"], d["avg_f1"] + d["std_f1"],
                    color=BLUE, alpha=0.15, lw=0)
    ax.plot(d[x], d["avg_f1"], color=BLUE, lw=2, marker="o", ms=4)
    # Circle and label on the selected value
    b = d[d[x] == best].iloc[0]
    ax.plot([best], [b["avg_f1"]], marker="o", ms=8, mfc="white", mec=BLUE, mew=2, zorder=3)
    ax.annotate(f"{b['avg_f1']:.3f}", (best, b["avg_f1"]), xytext=(0, 8),
                textcoords="offset points", ha="center", color=TEXT, fontsize=8)
    if log_x:
        ax.set_xscale("log")
    ax.set_title(title, fontsize=8.5, color=TEXT)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)

axes[0].set_ylabel("CV macro-F1")
axes[0].set_ylim(0.35, 0.95)   # depth 1 scores ~0.42, so the tree panel needs a wider range
for ax in axes[1:]:
    ax.set_ylim(0.82, 0.96)

plt.tight_layout()
plt.savefig("plots/tuning_curves.png", dpi=250, bbox_inches="tight")
print("\nSaved plots/tuning_curves.png")
