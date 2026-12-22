"""Tasks solved by plain, VTLR (ours) and plain + QRL in every environment, grouped by resemblance to real robot data
(21 Dec), with the strip of differences (VTLR minus plain + QRL) below the bars. Figure 6 of the summary.
Run: /scratch/js16012/envs/phase44_cpu/bin/python report/scripts/make_env_bars_strip_figure.py
Sources (report/appendix.tex): table "Learned Distances at Normal Goals" (tasks solved, mean of planner seeds 42-44;
AntMaze: mean of three training seeds; the others: training seed 42, with the FourRoom plain cell 67.3 at seed 42);
table "DROID: Three Measures" (end distance, 7 dimensions, mean of training seeds 42-44).
The groups are categories that the author assigned."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures")
ORANGE, NAVY, BLUE, INK = "#C96A12", "#14213D", "#2E6BD9", "#5A6470"
plt.rcParams.update({"font.size": 7, "font.family": "DejaVu Sans"})
env = ["AntMaze", "FourRoom", "Push-T", "Scene", "Cube"]
plain = [35.1, 67.3, 37.3, 49.3, 44.7]
vtlr = [69.8, 100.0, 43.3, 46.7, 64.0]
qrl = [82.0, 100.0, 48.0, 44.7, 48.0]
groups = [("navigation", 0, 1), ("manipulation", 2, 2), ("simulated\nrobot arm", 3, 4)]
series = [("plain", plain, ORANGE), ("VTLR (ours)", vtlr, NAVY), ("plain + QRL", qrl, BLUE)]

fig = plt.figure(figsize=(3.35, 1.72))
a = fig.add_axes([0.10, 0.535, 0.70, 0.385])
w = 0.26
for k, (name, vals, c) in enumerate(series):
    x = np.arange(len(env)) + (k - 1) * w
    a.bar(x, vals, w * 0.92, color=c, label=name)
    for xi, v in zip(x, vals):
        a.text(xi, v + 1.5, f"{v:.0f}", ha="center", va="bottom", fontsize=5.5, color="#1B1F24")
a.set_xticks(range(len(env))); a.set_xticklabels(env, fontsize=6)
a.set_ylim(0, 118); a.set_yticks([0, 50, 100]); a.set_ylabel("tasks solved (%)", fontsize=6.5)
a.tick_params(length=2, pad=1.5)
for s in ("top", "right"): a.spines[s].set_visible(False)
tr = a.get_xaxis_transform()
for name, lo, hi in groups:
    a.plot([lo - 0.4, hi + 0.4], [-0.2, -0.2], color=INK, lw=0.9, transform=tr, clip_on=False)
    a.text((lo + hi) / 2, -0.24, name, ha="center", va="top", fontsize=6, color=INK, transform=tr)
from matplotlib.patches import Patch
hs, ls = a.get_legend_handles_labels()
hs.append(Patch(facecolor=NAVY, edgecolor=BLUE, hatch="////", linewidth=0)); ls.append("VTLR + QRL")
a.legend(hs, ls, frameon=False, fontsize=5.6, ncol=4, loc="lower left", bbox_to_anchor=(-0.04, 0.97), handlelength=1.0, columnspacing=0.7, handletextpad=0.3, borderpad=0)

b = fig.add_axes([0.86, 0.535, 0.14, 0.385])
dv = [2.988, 2.884, 2.987, 2.702]
plt.rcParams["hatch.linewidth"] = 1.2
b.bar(range(3), dv[:3], 0.8, color=[ORANGE, NAVY, BLUE])
b.bar([3], dv[3:], 0.8, color=NAVY, edgecolor=BLUE, hatch="////", linewidth=0)
for i, v in enumerate(dv): b.text(i, v + 0.06, f"{v:.2f}", ha="center", va="bottom", fontsize=5.2, rotation=90, color="#1B1F24")
b.set_ylim(0, 3.9); b.set_yticks([0, 3]); b.set_xticks([1.5]); b.set_xticklabels(["DROID"], fontsize=6.5)
b.set_title("end distance\n(lower is better)", fontsize=5.5, pad=2)
b.tick_params(length=2, pad=1.5)
for s in ("top", "right"): b.spines[s].set_visible(False)
trb = b.get_xaxis_transform()
b.plot([-0.5, 3.5], [-0.2, -0.2], color=INK, lw=0.9, transform=trb, clip_on=False)
b.text(1.5, -0.24, "real\nrobot arm", ha="center", va="top", fontsize=6, color=INK, transform=trb)

MID, TEAL = "#E9EAEC", "#138A7E"
cmap = LinearSegmentedColormap.from_list("d", [BLUE, MID, TEAL]); norm = TwoSlopeNorm(vmin=-16, vcenter=0, vmax=16)
gap = [v - q for v, q in zip(vtlr, qrl)]
c = fig.add_axes([0.10, 0.175, 0.70, 0.085])
xs = np.linspace(-0.5, len(env) - 0.5, 500)
c.imshow(np.interp(xs, range(len(env)), gap)[None, :], cmap=cmap, norm=norm, aspect="auto", extent=[-0.5, len(env) - 0.5, 0, 1])
for i, g in enumerate(gap):
    c.text(i, 0.5, "0.0" if abs(g) < 0.05 else f"{g:+.1f}", ha="center", va="center", fontsize=6.5, fontweight="bold", color="white" if abs(g) > 9 else "#1B1F24")
c.set_xlim(a.get_xlim()); c.set_ylim(0, 1); c.set_xticks([]); c.set_yticks([])
for sp in c.spines.values(): sp.set_visible(False)
c.text(-0.5, 1.12, "plain + QRL ahead", color=BLUE, fontsize=5.6, ha="left", va="bottom")
c.text(len(env) - 0.5, 1.12, "VTLR (ours) ahead", color=TEAL, fontsize=5.6, ha="right", va="bottom")
d = fig.add_axes([0.87, 0.175, 0.12, 0.085])
d.imshow([[6.0]], cmap=cmap, norm=norm, aspect="auto", extent=[0, 1, 0, 1])
d.text(0.5, 0.5, f"{dv[2] - dv[1]:+.2f}", ha="center", va="center", fontsize=6.5, fontweight="bold", color="#1B1F24")
d.set_xticks([]); d.set_yticks([])
for sp in d.spines.values(): sp.set_visible(False)
d.text(0.5, 1.12, "end distance", color=INK, fontsize=5.6, ha="center", va="bottom")
fig.patches.append(matplotlib.patches.FancyArrowPatch((0.10, 0.105), (0.99, 0.105), transform=fig.transFigure, arrowstyle="->", mutation_scale=7, color=INK, lw=0.9))
fig.text(0.545, 0.085, "closer to real robot data", ha="center", va="top", fontsize=6, color=INK)
fig.savefig(os.path.join(OUT, "fig_env_bars_strip.pdf"), bbox_inches="tight", pad_inches=0.02)
fig.savefig(os.path.join(OUT, "fig_env_bars_strip.png"), dpi=260, bbox_inches="tight", pad_inches=0.02)
