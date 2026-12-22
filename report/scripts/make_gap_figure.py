"""VTLR minus plain + QRL, per environment, as a vertical color strip (21 Dec). Appendix figure only.
Run: /scratch/js16012/envs/phase44_cpu/bin/python report/scripts/make_gap_figure.py
Sources (all in report/appendix.tex):
  Table "Learned Distances at Normal Goals": tasks solved (%), mean of planner seeds 42-44.
    AntMaze: three training seeds. FourRoom, Push-T, Cube, Scene: training seed 42.
  Table "DROID: Three Measures": end distance over 7 dimensions, mean of training seeds 42-44.
Rows are grouped by what the goal is defined on: the agent's own position, one object pushed in a plane,
objects moved by an arm in 3-D, objects moved by a real arm. This is a property of the environment (how indirectly
the agent controls the goal quantity), not a measured number.
Within a group the rows are sorted by the value, and no order is claimed (Scene and Cube are the same simulated arm)."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures")
BLUE, MID, TEAL, INK = "#2E6BD9", "#E9EAEC", "#138A7E", "#5A6470"
plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans"})
env = ["AntMaze", "FourRoom", "Push-T", "Scene", "Cube"]
qrl = [82.0, 100.0, 48.0, 44.7, 48.0]
vtlr = [69.8, 100.0, 43.3, 46.7, 64.0]
gap = [v - q for v, q in zip(vtlr, qrl)]
groups = [("the agent's own\nposition", 0, 1), ("one object,\npushed in a plane", 2, 2), ("objects, moved by\nan arm in 3-D", 3, 4)]
cmap = LinearSegmentedColormap.from_list("d", [BLUE, MID, TEAL])
norm = TwoSlopeNorm(vmin=-16, vcenter=0, vmax=16)

fig = plt.figure(figsize=(5.2, 3.9))
a = fig.add_axes([0.46, 0.30, 0.20, 0.60])
fig.text(0.20, 0.95, "what the goal is defined on", fontsize=7.5, color=INK, ha="center", style="italic")
n = len(env)
ys = np.linspace(-0.5, n - 0.5, 400)
a.imshow(np.interp(ys, range(n), gap)[:, None], cmap=cmap, norm=norm, aspect="auto", extent=[0, 1, n - 0.5, -0.5])
for i, (e, g) in enumerate(zip(env, gap)):
    a.text(0.5, i, "0.0" if abs(g) < 0.05 else f"{g:+.1f}", ha="center", va="center", fontsize=11, fontweight="bold",
           color="white" if abs(g) > 9 else "#1B1F24")
    a.text(-0.08, i, e, ha="right", va="center", fontsize=9)
for name, lo, hi in groups:
    a.plot([-0.62, -0.62], [lo - 0.3, hi + 0.3], color=INK, lw=1.0, clip_on=False)
    a.text(-0.70, (lo + hi) / 2, name, ha="right", va="center", fontsize=7.5, color=INK)
a.set_xlim(0, 1); a.set_ylim(n - 0.5, -0.5)
a.set_xticks([]); a.set_yticks([])
for sp in a.spines.values(): sp.set_visible(False)
a.set_title("VTLR minus plain + QRL\n(tasks solved, points)", fontsize=8)
a.text(1.08, -0.3, "plain + QRL\nsolves more", color=BLUE, fontsize=7.5, va="center")
a.text(1.08, n - 0.7, "VTLR (ours)\nsolves more", color=TEAL, fontsize=7.5, va="center")

b = fig.add_axes([0.46, 0.08, 0.20, 0.12])
d = 2.987 - 2.884
b.imshow([[6.0]], cmap=cmap, norm=norm, aspect="auto", extent=[0, 1, 0.5, -0.5])
b.text(0.5, 0, f"{d:+.2f}", ha="center", va="center", fontsize=11, fontweight="bold", color="#1B1F24")
b.text(-0.08, 0, "DROID", ha="right", va="center", fontsize=9)
b.plot([-0.62, -0.62], [-0.3, 0.3], color=INK, lw=1.0, clip_on=False)
b.text(-0.70, 0, "objects, moved by\na real arm", ha="right", va="center", fontsize=7.5, color=INK)
b.text(1.08, 0, "end distance: plain + QRL\nminus VTLR (above 0: VTLR\nbetter; within the noise\nbetween seeds)", fontsize=6.5, va="center", color=INK)
b.set_xlim(0, 1); b.set_ylim(0.5, -0.5); b.set_xticks([]); b.set_yticks([])
for sp in b.spines.values(): sp.set_visible(False)
fig.savefig(os.path.join(OUT, "appendix_gap_per_env.pdf"), bbox_inches="tight")
fig.savefig(os.path.join(OUT, "appendix_gap_per_env.png"), dpi=200, bbox_inches="tight")
print([round(g, 1) for g in gap])
