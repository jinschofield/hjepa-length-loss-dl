"""Plain, VTL, the residual predictor and VTLR (ours): the two changes together (21 Dec). Figure of the section
"Interaction with the Residual Predictor" of the summary.
Run: /scratch/js16012/envs/phase44_cpu/bin/python report/scripts/make_interaction_figure.py
Sources (report/appendix.tex): table "Far Goals per Training Seed" and the list below it (AntMaze normal goals:
residual 51.3, VTLR 72.7), table "Tasks Solved per Training Seed and Planner Seed" (plain 42.0, VTL 51.3).
Training seed 42, mean of planner seeds 42-44."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures")
C = {"plain": "#C96A12", "VTL": "#138A7E", "residual": "#8E6BBF", "VTLR (ours)": "#14213D"}
plt.rcParams.update({"font.size": 7, "font.family": "DejaVu Sans"})
groups = ["AntMaze\nnormal goals", "AntMaze\nfar goals (5 cells)", "FourRoom\nfar goals (3 doors)"]
vals = {"plain": [42.0, 8.7, 1.3], "VTL": [51.3, 4.7, 0.7], "residual": [51.3, 5.3, 24.0], "VTLR (ours)": [72.7, 28.7, 68.0]}
fig = plt.figure(figsize=(3.35, 1.15))
a = fig.add_axes([0.10, 0.22, 0.89, 0.64])
w = 0.2
for k, (name, v) in enumerate(vals.items()):
    x = np.arange(3) + (k - 1.5) * w
    a.bar(x, v, w * 0.92, color=C[name], label=name)
    for xi, vi in zip(x, v):
        a.text(xi, vi + 1.5, f"{vi:.0f}", ha="center", va="bottom", fontsize=5.5, color="#1B1F24")
a.set_xticks(range(3)); a.set_xticklabels(groups, fontsize=6)
a.set_ylim(0, 88); a.set_yticks([0, 40, 80]); a.set_ylabel("tasks solved (%)", fontsize=6.5)
a.tick_params(length=2, pad=1.5)
for s in ("top", "right"): a.spines[s].set_visible(False)
a.legend(frameon=False, fontsize=6, ncol=4, loc="lower left", bbox_to_anchor=(-0.02, 0.98), handlelength=1.0, columnspacing=1.0, handletextpad=0.4, borderpad=0)
fig.savefig(os.path.join(OUT, "fig_interaction.pdf"), bbox_inches="tight", pad_inches=0.02)
fig.savefig(os.path.join(OUT, "fig_interaction.png"), dpi=260, bbox_inches="tight", pad_inches=0.02)
