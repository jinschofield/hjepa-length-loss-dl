"""Schematic of the top level trained with the length loss. Writes report/figures/schematic.pdf."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = os.path.join(os.path.dirname(__file__), "..", "figures")
INK, L1, L2, LEN, GREY = "#14213D", "#2E6BD9", "#138A7E", "#C96A12", "#8A94A0"
plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans"})
fig, ax = plt.subplots(figsize=(7.0, 2.05))
ax.set_xlim(0, 14)
ax.set_ylim(0, 4.1)
ax.axis("off")


def box(x, y, w, h, text, c, fill="white", fs=8, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc=fill, ec=c, lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK, weight="bold" if bold else "normal")


def arrow(x0, y0, x1, y1, c=INK, ls="-"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=8, color=c, lw=1.0, ls=ls))


# Level 1: frames are encoded into states; real actions step them.
xs = [0.3 + 1.05 * i for i in range(7)]
for i, x in enumerate(xs):
    box(x, 0.25, 0.75, 0.5, f"$z_{{{i}}}$", L1)
    if i < 6:
        arrow(x + 0.75, 0.5, xs[i + 1], 0.5, L1)
        ax.text(x + 0.9, 0.82, f"$a_{{{i}}}$", ha="center", fontsize=7, color=L1)
ax.text(0.3, 0.02, "level 1: frame encoder, real actions", fontsize=7, color=L1, va="bottom")

# Segments of random length 1 to 3.
segs = [(0, 2), (2, 3), (3, 6)]
for k, (a, b) in enumerate(segs):
    x0, x1 = xs[a] + 0.375, xs[b] + 0.375
    ax.plot([x0, x0, x1, x1], [1.12, 1.22, 1.22, 1.12], color=LEN, lw=1.1)
    ax.text((x0 + x1) / 2, 1.3, f"$\\ell={b - a}$", ha="center", fontsize=7, color=LEN)

# Action encoder over one segment, then the level-2 predictor and the length head.
box(3.0, 1.75, 2.3, 0.55, "action encoder", INK)
arrow((xs[3] + xs[6]) / 2 + 0.375, 1.22, 4.6, 1.75, LEN)
ax.text(5.45, 2.3, "$u$", fontsize=8, color=INK, va="center")
box(6.0, 2.55, 2.6, 0.6, "level-2 predictor", L2, fs=8, bold=True)
box(6.0, 1.6, 2.6, 0.55, "length head", LEN)
arrow(5.3, 2.02, 6.0, 2.8, INK)
arrow(5.3, 2.02, 6.0, 1.88, INK)
ax.text(5.55, 3.55, "length input $\\ell$\n(held at 2 when planning)", fontsize=7, color=LEN, ha="center")
arrow(5.55, 3.42, 6.0, 3.0, LEN)
box(9.3, 2.55, 1.2, 0.6, "$\\hat z_6$", L2)
arrow(8.6, 2.85, 9.3, 2.85, L2)
box(9.3, 1.6, 1.2, 0.55, "$\\hat\\ell$", LEN)
arrow(8.6, 1.88, 9.3, 1.88, LEN)

# Losses.
ax.text(10.8, 2.85, "prediction loss\nagainst $z_6$", fontsize=7, va="center", color=INK)
ax.text(10.8, 1.88, "length loss:\ncross-entropy, weight 0.1", fontsize=7, va="center", color=LEN)
box(xs[3] - 0.05, 2.55, 0.85, 0.6, "$z_3$", L2)
arrow(xs[3] + 0.375, 0.75, xs[3] + 0.375, 1.1, GREY, ls=":")
arrow(xs[3] + 0.8, 2.85, 6.0, 2.85, L2)
arrow(xs[3] + 0.8, 2.75, 6.0, 2.0, L2)
arrow(xs[6] + 0.375, 0.75, 10.8 + 0.4, 2.55, GREY, ls=":")
ax.text(12.4, 0.5, "planner: gradient descent\non $u$ at level 2", fontsize=7, color=GREY, ha="center", va="center")
fig.tight_layout(pad=0.1)
fig.savefig(f"{OUT}/schematic.pdf")
