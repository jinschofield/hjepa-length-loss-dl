"""VTLR minus plain + QRL per environment, grouped by resemblance to real robot data (21 Dec). Figure 5 of the summary.
Run: /scratch/js16012/envs/phase44_cpu/bin/python report/scripts/make_resemblance_figure.py
Sources (report/appendix.tex): table "Learned Distances at Normal Goals" (tasks solved, mean of planner seeds 42-44;
AntMaze three training seeds, the others training seed 42); table "DROID: Three Measures" (end distance, 7 dimensions,
mean of training seeds 42-44).
The groups (navigation, pushing in a plane, simulated robot arm, real robot arm) are categories, not a measurement.
Inside a group the rows are sorted by the number and no order is claimed."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures")
BLUE, MID, TEAL, INK = "#2E6BD9", "#E9EAEC", "#138A7E", "#5A6470"
plt.rcParams.update({"font.size": 7, "font.family": "DejaVu Sans"})
env = ["AntMaze", "FourRoom", "Push-T", "Scene", "Cube"]
qrl = [82.0, 100.0, 48.0, 44.7, 48.0]
vtlr = [69.8, 100.0, 43.3, 46.7, 64.0]
gap = [v - q for v, q in zip(vtlr, qrl)]
groups = [("navigation", 0, 1), ("manipulation", 2, 2), ("simulated\nrobot arm", 3, 4)]
cmap = LinearSegmentedColormap.from_list("d", [BLUE, MID, TEAL])
norm = TwoSlopeNorm(vmin=-16, vcenter=0, vmax=16)

fig = plt.figure(figsize=(2.0, 2.05))
a = fig.add_axes([0.66, 0.30, 0.32, 0.56])
n = len(env)
ys = np.linspace(-0.5, n - 0.5, 400)
a.imshow(np.interp(ys, range(n), gap)[:, None], cmap=cmap, norm=norm, aspect="auto", extent=[0, 1, n - 0.5, -0.5])
for i, (e, g) in enumerate(zip(env, gap)):
    a.text(0.5, i, "0.0" if abs(g) < 0.05 else f"{g:+.1f}", ha="center", va="center", fontsize=8, fontweight="bold",
           color="white" if abs(g) > 9 else "#1B1F24")
    a.text(-0.06, i, e, ha="right", va="center", fontsize=7)
for name, lo, hi in groups:
    a.plot([-0.9, -0.9], [lo - 0.3, hi + 0.3], color=INK, lw=0.9, clip_on=False)
    a.text(-0.96, (lo + hi) / 2, name, ha="right", va="center", fontsize=6, color=INK)
a.set_xlim(0, 1); a.set_ylim(n - 0.5, -0.5); a.set_xticks([]); a.set_yticks([])
for sp in a.spines.values(): sp.set_visible(False)
a.text(0.5, -0.62, "plain + QRL ahead", color=BLUE, fontsize=6, ha="center", va="bottom")
a.text(0.5, n - 0.38, "VTLR (ours) ahead", color=TEAL, fontsize=6, ha="center", va="top")
a.annotate("", xy=(-1.93, n + 1.15), xytext=(-1.93, -0.4), arrowprops=dict(arrowstyle="->", color=INK, lw=0.9), annotation_clip=False)
a.text(-1.99, (n + 0.7) / 2, "closer to real robot data", rotation=90, ha="right", va="center", fontsize=6, color=INK)

b = fig.add_axes([0.66, 0.05, 0.32, 0.11])
d = 2.987 - 2.884
b.imshow([[6.0]], cmap=cmap, norm=norm, aspect="auto", extent=[0, 1, 0.5, -0.5])
b.text(0.5, 0, f"{d:+.2f}", ha="center", va="center", fontsize=8, fontweight="bold", color="#1B1F24")
b.text(-0.06, 0, "DROID", ha="right", va="center", fontsize=7)
b.plot([-0.9, -0.9], [-0.3, 0.3], color=INK, lw=0.9, clip_on=False)
b.text(-0.96, 0, "real\nrobot arm", ha="right", va="center", fontsize=6, color=INK)
b.set_xlim(0, 1); b.set_ylim(0.5, -0.5); b.set_xticks([]); b.set_yticks([])
for sp in b.spines.values(): sp.set_visible(False)
fig.savefig(os.path.join(OUT, "fig_resemblance.pdf"), bbox_inches="tight", pad_inches=0.02)
fig.savefig(os.path.join(OUT, "fig_resemblance.png"), dpi=220, bbox_inches="tight", pad_inches=0.02)
print([round(g, 1) for g in gap])
