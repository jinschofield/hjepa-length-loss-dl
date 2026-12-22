"""Figures for the six-slide DL talk. Every number is read from a result file or from figures/numbers.json
(written by make_figures.py and make_problem_figure.py from result files).
Run: /scratch/js16012/envs/phase44_cpu/bin/python report/scripts/make_talk_figures.py
Writes report/talk/figures/{results,cause,compare}.pdf and talk/figures/talk_numbers.json."""
import glob, json, os, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "talk", "figures")
N = json.load(open(os.path.join(HERE, "..", "figures", "numbers.json")))
T = "/scratch/js16012/hjepa_home/results"
B = "/scratch/js16012/burst_results"
C = {"plain": "#C96A12", "length loss": "#138A7E", "both": "#14213D", "qrl": "#2E6BD9", "t2g": "#8A94A0", "readout": "#8A94A0"}
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans"})


def runs(*patterns):
    for p in patterns:
        v = []
        for m in sorted(glob.glob(p)):
            x = re.search(r"success_rate:\s*([\d.]+)", open(m).read())
            if x:
                v.append(float(x.group(1)))
        if len(v) == 3:
            return v
    raise SystemExit(f"need three planner seeds: {patterns}")


out = {}

# Slide 3: tasks solved, plain against the length loss, 3 training x 3 planner seeds.
P = N["problem"]
envs = ["AntMaze", "FourRoom", "Cube", "Push-T"]
fig, ax = plt.subplots(figsize=(6.4, 3.0))
x = np.arange(len(envs)); w = 0.36
a = [P["success_3x3"][e]["plain"] for e in envs]; b = [P["success_3x3"][e]["length_loss"] for e in envs]
ax.bar(x - w / 2 - 0.01, a, w, color=C["plain"], label="plain")
ax.bar(x + w / 2 + 0.01, b, w, color=C["length loss"], label="length loss")
for i, e in enumerate(envs):
    g, lo, hi = P["gain_ci"][e]
    sig = lo > 0 or hi < 0
    ax.text(i - w / 2, a[i] + 1.5, f"{a[i]:.0f}", ha="center", fontsize=10)
    ax.text(i + w / 2, b[i] + 1.5, f"{b[i]:.0f}", ha="center", fontsize=10)
    ax.text(i, 101, f"{g:+.0f} [{lo:+.0f}, {hi:+.0f}]", ha="center", fontsize=9, color="black" if sig else "#8A94A0", fontweight="bold" if sig else "normal")
ax.set_xticks(x); ax.set_xticklabels(envs); ax.set_ylim(0, 112); ax.set_yticks([0, 25, 50, 75, 100]); ax.set_ylabel("tasks solved (%)")
ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(1.0, 0.86), fontsize=10)
fig.tight_layout(); fig.savefig(f"{OUT}/results.pdf"); plt.close(fig)
out["results"] = {e: {"plain": a[i], "length loss": b[i], "gain_ci": P["gain_ci"][e]} for i, e in enumerate(envs)}

# Slide 4: the two causal tests (means over the training seeds in numbers.json).
fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.9), sharey=True)
out["cause"] = {}
for ax, e in zip(axs, ["AntMaze", "FourRoom"]):
    c = P["cause"][e]
    vals = [np.mean(c["plain"]), np.mean(c["read-out"]), np.mean(c["ll_ref"]), np.mean(c["len2"])]
    labs = ["plain", "plain +\nposition\nread-out", "length\nloss", "length loss,\nlong moves\nremoved"]
    cols = [C["plain"], C["readout"], C["length loss"], C["length loss"]]
    bars = ax.bar(range(4), vals, 0.62, color=cols)
    bars[3].set_alpha(0.45)
    for i, v in enumerate(vals):
        ax.text(i, v + 1.5, f"{v:.0f}", ha="center", fontsize=10)
    ax.set_xticks(range(4)); ax.set_xticklabels(labs, fontsize=8.5); ax.set_title(e, fontsize=11); ax.set_ylim(0, 112); ax.set_yticks([0, 25, 50, 75, 100])
    out["cause"][e] = dict(zip(["plain", "read-out", "length loss", "long moves removed"], vals))
axs[0].set_ylabel("tasks solved (%)")
fig.tight_layout(); fig.savefig(f"{OUT}/cause.pdf"); plt.close(fig)

# Slide 4 (six-slide deck with a title slide): results and the two causal tests in one row.
fig, axs = plt.subplots(1, 3, figsize=(10.4, 3.1), gridspec_kw={"width_ratios": [1.5, 1, 1]})
ax = axs[0]; x = np.arange(len(envs)); w = 0.36
ax.bar(x - w / 2 - 0.01, a, w, color=C["plain"], label="plain")
ax.bar(x + w / 2 + 0.01, b, w, color=C["length loss"], label="length loss")
for i, e in enumerate(envs):
    g, lo, hi = P["gain_ci"][e]; sig = lo > 0 or hi < 0
    ax.text(i - w / 2, a[i] + 1.5, f"{a[i]:.0f}", ha="center", fontsize=9.5)
    ax.text(i + w / 2, b[i] + 1.5, f"{b[i]:.0f}", ha="center", fontsize=9.5)
    ax.text(i, 100, f"{g:+.0f}" if sig else f"{g:+.0f} n.s.", ha="center", fontsize=10, color="black" if sig else "#8A94A0", fontweight="bold" if sig else "normal")
ax.set_xticks(x); ax.set_xticklabels(envs); ax.set_ylim(0, 112); ax.set_yticks([0, 25, 50, 75, 100]); ax.set_ylabel("tasks solved (%)")
ax.set_title("(a) Does it help?", fontsize=11, loc="left"); ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(1.03, 1.19), fontsize=9, ncol=2, columnspacing=1.0, handlelength=1.2)
for ax, e, t in zip(axs[1:], ["AntMaze", "FourRoom"], ["(b) Cause, AntMaze", "(c) Cause, FourRoom"]):
    c = out["cause"][e]; vals = list(c.values())
    labs = ["plain", "plain +\nread-out", "length\nloss", "long moves\nremoved"]
    bars = ax.bar(range(4), vals, 0.62, color=[C["plain"], C["readout"], C["length loss"], C["length loss"]]); bars[3].set_alpha(0.45)
    for i, v in enumerate(vals):
        ax.text(i, v + 1.5, f"{v:.0f}", ha="center", fontsize=9.5)
    ax.set_xticks(range(4)); ax.set_xticklabels(labs, fontsize=8); ax.set_title(t, fontsize=11, loc="left"); ax.set_ylim(0, 112); ax.set_yticks([0, 25, 50, 75, 100]); ax.set_yticklabels([])
fig.tight_layout(); fig.savefig(f"{OUT}/evidence.pdf"); plt.close(fig)

# Slide 5: where the task lies on the level-2 goal-distance curve (plain model; diag_levelflat.py outputs, Dec 16).
DG = "/scratch/js16012/hjepa_home/results/diag"
LF = json.load(open("/scratch/js16012/tmp/bypass/levelflat/levelflat_summary_d16.json"))
names = {"ant": "AntMaze", "fourroom": "FourRoom", "pusht": "Push-T", "cube": "Cube", "scene": "Scene"}
gain = {"ant": P["gain_ci"]["AntMaze"], "fourroom": P["gain_ci"]["FourRoom"], "pusht": P["gain_ci"]["Push-T"], "cube": P["gain_ci"]["Cube"]}
sc_pl = runs(f"{T}/scene_l2o_fixed2_fd2/scene_l2_seg/p4?/metrics.yaml"); sc_ll = runs(f"{T}/scene_l2o_rand_uni_fd2/scene_l2_seg/p4?/metrics.yaml")
fig, axs = plt.subplots(1, 5, figsize=(11.2, 3.5), sharey=True)
out["where"] = {}
for ax, e in zip(axs, names):
    rep = json.load(open(f"{DG}/levelflat_{e}_d16.json")); kind = "xy" if rep.get("typical_xy_move_l1") is not None else "time"
    L = [v for k, v in rep["main"].items() if k == "L2" or k.startswith("L2/")]
    n = min(len(l[kind]["C"]) for l in L); x = np.array(L[0][kind]["r"][:n])
    Y = np.array([np.array(l[kind]["C"][:n]) / l[kind + "_r90"]["plateau"] for l in L]).mean(0)
    task = LF[e]["L2"]["own_range_real"]; r90 = LF[e]["L2"]["r90"][0]
    xmax = max(1.35 * task, 1.5 * r90)
    ax.axvspan(0, task, color="#C96A12", alpha=0.13, lw=0)
    ax.plot(x, Y, color="#14213D", lw=2.2)
    ax.axhline(1, color="#8A94A0", lw=0.8, ls="--")
    ax.set_xlim(0, xmax); ax.set_ylim(0, 1.25); ax.set_yticks([0, 0.5, 1.0])
    ax.set_title(names[e], fontsize=11, loc="left")
    ax.set_xlabel("real distance (moves)" if kind == "xy" else "real distance (steps)", fontsize=9)
    ax.text(task / 2, 1.17, "task", ha="center", fontsize=9, color="#8A4A0C")
    if e == "scene":
        g = float(np.mean(sc_ll) - np.mean(sc_pl)); txt = f"length loss {g:+.0f}*"; sig = False
    else:
        g, lo, hi = gain[e]; sig = lo > 0 or hi < 0; txt = f"length loss {g:+.0f}" + ("" if sig else " n.s.")
    ax.text(0.97, 0.06, txt, transform=ax.transAxes, ha="right", fontsize=9.5, fontweight="bold" if sig else "normal", color="#138A7E" if sig else "#6B7480")
    out["where"][names[e]] = {"task_range": task, "r90": r90, "task_over_r90": task / r90, "length_loss_gain": g}
axs[0].set_ylabel("planner's distance\n(1 = two unrelated states)", fontsize=9)
fig.tight_layout(); fig.savefig(f"{OUT}/where.pdf"); plt.close(fig)

# Slide 5 (older numbering): plain, both (length loss + residual), plain + QRL; training seed 42, three planner seeds.
cells = {
    "AntMaze": ("l2o_fixed2_fd2/ant_l2_seg{}", "l2o_fact_uni_resid_fd2/ant_l2_seg{}"),
    "AntMaze\nfar": ("l2o_fixed2_fd2/ant_l2_seg_d5{}", "l2o_fact_uni_resid_fd2/ant_l2_seg_d5{}"),
    "FourRoom\nfar": ("fourroom_l2o_fixed2_fd2/{}", "fourroom_l2o_fact_uni_resid_fd2/{}"),
    "Cube": ("cube_l2o_fixed2_fd2/cube_l2_seg{}", "cube_l2o_fact_uni_resid_fd2/cube_l2_seg{}"),
    "Push-T": ("pusht_l2o_fixed2_fd2/pusht_l2_seg{}", "pusht_l2o_fact_uni_resid_fd2/pusht_l2_seg{}"),
}


def cell(stem, tag):
    if "fourroom" in stem:
        d = stem.format("cpu_c3" if tag == "" else "far_c3" + tag)
    else:
        d = stem.format(tag)
    return runs(f"{T}/{d}/p4?/metrics.yaml", f"{B}/{d}/p4?/metrics.yaml", f"{T}/{d}*/p4?/metrics.yaml")


comp = {}
for k, (pl, bo) in cells.items():
    comp[k] = {"plain": cell(pl, ""), "both": cell(bo, ""), "plain + QRL": cell(pl, "_dc_qrl")}
comp["FourRoom\nfar"]["both + T2G"] = cell(cells["FourRoom\nfar"][1], "_dc_t2g")
out["compare"] = {k.replace("\n", " "): v for k, v in comp.items()}
fig, ax = plt.subplots(figsize=(6.6, 3.0))
x = np.arange(len(comp)); w = 0.26
for j, (s, col) in enumerate([("plain", C["plain"]), ("both", C["both"]), ("plain + QRL", C["qrl"])]):
    v = [np.mean(comp[k][s]) for k in comp]
    ax.bar(x + (j - 1) * (w + 0.015), v, w, color=col, label={"plain": "plain", "both": "length loss + residual", "plain + QRL": "plain + QRL"}[s])
    for i, u in enumerate(v):
        ax.text(x[i] + (j - 1) * (w + 0.015), u + 1.5, f"{u:.0f}", ha="center", fontsize=8.5)
ax.set_xticks(x); ax.set_xticklabels(list(comp)); ax.set_ylim(0, 112); ax.set_yticks([0, 25, 50, 75, 100]); ax.set_ylabel("tasks solved (%)")
ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.16), fontsize=9.5, columnspacing=1.2, handlelength=1.2)
fig.tight_layout(); fig.savefig(f"{OUT}/compare.pdf"); plt.close(fig)

# Slide 5 (final six-slide deck): the two causal tests and the comparison with a learned distance.
fig, axs = plt.subplots(1, 3, figsize=(11.2, 3.1), gridspec_kw={"width_ratios": [1, 1, 1.9]})
for ax, e, t in zip(axs[:2], ["AntMaze", "FourRoom"], ["(a) Cause, AntMaze", "(b) Cause, FourRoom"]):
    vals = list(out["cause"][e].values())
    bars = ax.bar(range(4), vals, 0.62, color=[C["plain"], C["readout"], C["length loss"], C["length loss"]]); bars[3].set_alpha(0.45)
    for i, v in enumerate(vals):
        ax.text(i, v + 1.5, f"{v:.0f}", ha="center", fontsize=9.5)
    ax.set_xticks(range(4)); ax.set_xticklabels(["plain", "plain +\nread-out", "length\nloss", "long moves\nremoved"], fontsize=8)
    ax.set_title(t, fontsize=11, loc="left"); ax.set_ylim(0, 112); ax.set_yticks([0, 25, 50, 75, 100])
axs[0].set_ylabel("tasks solved (%)"); axs[1].set_yticklabels([])
ax = axs[2]; x = np.arange(len(comp)); w = 0.26
for j, (sname, col, lab) in enumerate([("plain", C["plain"], "plain"), ("both", C["both"], "length loss + residual"), ("plain + QRL", C["qrl"], "plain + QRL")]):
    v = [np.mean(comp[k][sname]) for k in comp]
    ax.bar(x + (j - 1) * (w + 0.015), v, w, color=col, label=lab)
    for i, u in enumerate(v):
        ax.text(x[i] + (j - 1) * (w + 0.015), u + 1.5, f"{u:.0f}", ha="center", fontsize=8.5)
ax.set_xticks(x); ax.set_xticklabels(list(comp), fontsize=9); ax.set_ylim(0, 112); ax.set_yticks([0, 25, 50, 75, 100]); ax.set_yticklabels([])
ax.set_title("(c) Against a learned distance", fontsize=11, loc="left")
ax.legend(frameon=False, ncol=3, loc="upper right", bbox_to_anchor=(1.01, 1.02), fontsize=8.5, columnspacing=1.0, handlelength=1.1)
fig.tight_layout(); fig.savefig(f"{OUT}/cause_compare.pdf"); plt.close(fig)

# Decluttered slide 4: one chart, five lines. x = real distance as a share of the task's range.
EC = {"ant": "#5E16CA", "fourroom": "#809C11", "pusht": "#E82CE8", "cube": "#9C2D11", "scene": "#8B2376"}
fig, ax = plt.subplots(figsize=(8.6, 3.9))
ends = {}
for e in names:
    rep = json.load(open(f"{DG}/levelflat_{e}_d16.json")); kind = "xy" if rep.get("typical_xy_move_l1") is not None else "time"
    L = [v for k, v in rep["main"].items() if k == "L2" or k.startswith("L2/")]
    n = min(len(l[kind]["C"]) for l in L); x = np.array(L[0][kind]["r"][:n]) / LF[e]["L2"]["own_range_real"]
    Y = np.array([np.array(l[kind]["C"][:n]) / l[kind + "_r90"]["plateau"] for l in L]).mean(0)
    m = x <= 1.0
    xs = np.append(x[m], 1.0); ys = np.append(Y[m], np.interp(1.0, x, Y))
    ax.plot(xs, ys, color=EC[e], lw=3.2, solid_capstyle="round"); ends[e] = ys[-1]
    out["where"][names[e]]["distance_at_task_range"] = float(ys[-1])
ypos = {"ant": 1.14, "fourroom": 1.02, "pusht": 0.90, "cube": ends["cube"], "scene": ends["scene"] + 0.02}
for e in names:
    w = out["where"][names[e]]; g = w["length_loss_gain"]; sig = e in ("ant", "fourroom")
    ax.plot([1.0, 1.035], [ends[e], ypos[e]], color=EC[e], lw=1)
    ax.text(1.045, ypos[e], names[e], color=EC[e], fontsize=13, fontweight="bold", va="center")
    ax.text(1.24, ypos[e], f"{g:+.0f}" + ("" if sig else (" *" if e == "scene" else " n.s.")), color="#14213D" if sig else "#6B7480", fontsize=13, fontweight="bold" if sig else "normal", va="center")
ax.text(1.24, 1.27, "gain with\nlength loss", fontsize=10.5, color="#5B6573", va="center")
ax.axhline(1, color="#9AA3AF", lw=1.2, ls="--"); ax.text(0.01, 1.08, "as far as two\nunrelated states", fontsize=10.5, color="#5B6573", va="bottom")
ax.set_xlim(0, 1.42); ax.set_ylim(0, 1.34); ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0]); ax.set_xticklabels(["0", "", "half the task", "", "whole task"], fontsize=11.5)
ax.set_yticks([0, 0.5, 1.0]); ax.tick_params(axis="y", labelsize=11.5); ax.spines["bottom"].set_bounds(0, 1.0)
ax.set_ylabel("planner's goal distance", fontsize=12); ax.set_xlabel("real distance between two states", fontsize=12, x=0.35)
fig.tight_layout(); fig.savefig(f"{OUT}/where_one.pdf"); plt.close(fig)

# Decluttered slide 5: two charts. Cause (two environments in one chart) and the comparison.
fig, axs = plt.subplots(1, 2, figsize=(11.0, 3.9), gridspec_kw={"width_ratios": [1, 1.25]})
ax = axs[0]; labs = ["plain", "plain + working\ndistance", "length loss", "length loss,\nlong moves removed"]; cols = [C["plain"], C["readout"], C["length loss"], C["length loss"]]
for gi, e in enumerate(["AntMaze", "FourRoom"]):
    vals = list(out["cause"][e].values())
    for i, v in enumerate(vals):
        b = ax.bar(gi * 4.8 + i, v, 0.8, color=cols[i], alpha=0.45 if i == 3 else 1.0, label=labs[i] if gi == 0 else None)
        ax.text(gi * 4.8 + i, v + 2, f"{v:.0f}", ha="center", fontsize=12, fontweight="bold", color="#14213D")
ax.set_xticks([1.5, 6.3]); ax.set_xticklabels(["AntMaze", "FourRoom"], fontsize=13); ax.set_ylim(0, 118); ax.set_yticks([0, 50, 100]); ax.tick_params(axis="y", labelsize=11.5)
ax.set_ylabel("tasks solved (%)", fontsize=12); ax.set_title("The cause", fontsize=14, loc="left", fontweight="bold", pad=50)
ax.legend(frameon=False, ncol=2, loc="lower left", bbox_to_anchor=(-0.02, 1.0), fontsize=10, columnspacing=1.0, handlelength=1.0)
ax = axs[1]; keys = ["AntMaze", "FourRoom\nfar", "Cube"]; x = np.arange(len(keys)); w = 0.27
for j, (sname, col, lab) in enumerate([("plain", C["plain"], "plain"), ("both", C["both"], "length loss + residual"), ("plain + QRL", C["qrl"], "plain + QRL")]):
    v = [np.mean(comp[k][sname]) for k in keys]
    ax.bar(x + (j - 1) * (w + 0.02), v, w, color=col, label=lab)
    for i, u in enumerate(v):
        ax.text(x[i] + (j - 1) * (w + 0.02), u + 2, f"{u:.0f}", ha="center", fontsize=12, fontweight="bold", color="#14213D")
ax.set_xticks(x); ax.set_xticklabels(["AntMaze", "FourRoom, far goals", "Cube"], fontsize=13); ax.set_ylim(0, 118); ax.set_yticks([0, 50, 100]); ax.set_yticklabels([])
ax.set_title("Against a learned distance", fontsize=14, loc="left", fontweight="bold", pad=50)
ax.legend(frameon=False, ncol=3, loc="lower left", bbox_to_anchor=(-0.02, 1.0), fontsize=10, columnspacing=1.0, handlelength=1.0)
fig.tight_layout(); fig.savefig(f"{OUT}/cause_compare_two.pdf"); plt.close(fig)

# Final deck, slide 2 (right): the distance curves without the gains (the problem, before the fix).
fig, ax = plt.subplots(figsize=(6.6, 4.3))
ypos = {"ant": 1.16, "fourroom": 1.03, "pusht": 0.90, "cube": ends["cube"], "scene": ends["scene"] + 0.03}
for e in names:
    rep = json.load(open(f"{DG}/levelflat_{e}_d16.json")); kind = "xy" if rep.get("typical_xy_move_l1") is not None else "time"
    L = [v for k, v in rep["main"].items() if k == "L2" or k.startswith("L2/")]
    n = min(len(l[kind]["C"]) for l in L); x = np.array(L[0][kind]["r"][:n]) / LF[e]["L2"]["own_range_real"]
    Y = np.array([np.array(l[kind]["C"][:n]) / l[kind + "_r90"]["plateau"] for l in L]).mean(0)
    m = x <= 1.0; xs = np.append(x[m], 1.0); ys = np.append(Y[m], np.interp(1.0, x, Y))
    ax.plot(xs, ys, color=EC[e], lw=3.4, solid_capstyle="round")
    ax.plot([1.0, 1.035], [ends[e], ypos[e]], color=EC[e], lw=1)
    ax.text(1.045, ypos[e], names[e], color=EC[e], fontsize=14, fontweight="bold", va="center")
ax.axhline(1, color="#9AA3AF", lw=1.2, ls="--"); ax.text(0.01, 1.08, "as far as two\nunrelated states", fontsize=11, color="#5B6573", va="bottom")
ax.set_xlim(0, 1.36); ax.set_ylim(0, 1.34); ax.set_xticks([0, 0.5, 1.0]); ax.set_xticklabels(["0", "half the task", "whole task"], fontsize=12.5)
ax.set_yticks([0, 0.5, 1.0]); ax.tick_params(axis="y", labelsize=12); ax.spines["bottom"].set_bounds(0, 1.0)
ax.set_ylabel("planner's goal distance", fontsize=13); ax.set_xlabel("real distance between two states", fontsize=13, x=0.37)
fig.tight_layout(); fig.savefig(f"{OUT}/where_problem.pdf"); plt.close(fig)

# Final deck, slide 4: the benefit (plain against the length loss) and the cause.
fig, axs = plt.subplots(1, 2, figsize=(11.0, 3.9), gridspec_kw={"width_ratios": [1.15, 1]})
ax = axs[0]; order = ["AntMaze", "FourRoom", "Push-T", "Cube"]; x = np.arange(4); w = 0.38
ap = [P["success_3x3"][e]["plain"] for e in order]; bl = [P["success_3x3"][e]["length_loss"] for e in order]
ax.bar(x - w / 2 - 0.01, ap, w, color=C["plain"], label="plain"); ax.bar(x + w / 2 + 0.01, bl, w, color=C["length loss"], label="length loss")
for i, e in enumerate(order):
    ax.text(i - w / 2, ap[i] + 2, f"{ap[i]:.0f}", ha="center", fontsize=12, fontweight="bold", color="#14213D")
    ax.text(i + w / 2, bl[i] + 2, f"{bl[i]:.0f}", ha="center", fontsize=12, fontweight="bold", color="#14213D")
ax.set_xticks(x); ax.set_xticklabels(order, fontsize=13); ax.set_ylim(0, 118); ax.set_yticks([0, 50, 100]); ax.tick_params(axis="y", labelsize=11.5)
ax.set_ylabel("tasks solved (%)", fontsize=12); ax.set_title("The benefit", fontsize=14, loc="left", fontweight="bold", pad=50)
ax.legend(frameon=False, ncol=2, loc="lower left", bbox_to_anchor=(-0.02, 1.0), fontsize=10.5, columnspacing=1.0, handlelength=1.0)
ax = axs[1]; labs = ["plain", "plain + working\ndistance", "length loss", "length loss,\nlong moves removed"]; cols = [C["plain"], C["readout"], C["length loss"], C["length loss"]]
for gi, e in enumerate(["AntMaze", "FourRoom"]):
    vals = list(out["cause"][e].values())
    for i, v in enumerate(vals):
        ax.bar(gi * 4.8 + i, v, 0.8, color=cols[i], alpha=0.45 if i == 3 else 1.0, label=labs[i] if gi == 0 and i in (1, 3) else None)
        ax.text(gi * 4.8 + i, v + 2, f"{v:.0f}", ha="center", fontsize=12, fontweight="bold", color="#14213D")
ax.set_xticks([1.5, 6.3]); ax.set_xticklabels(["AntMaze", "FourRoom"], fontsize=13); ax.set_ylim(0, 118); ax.set_yticks([0, 50, 100]); ax.set_yticklabels([])
ax.set_title("The cause", fontsize=14, loc="left", fontweight="bold", pad=50)
ax.legend(frameon=False, ncol=2, loc="lower left", bbox_to_anchor=(-0.02, 1.0), fontsize=10.5, columnspacing=1.0, handlelength=1.0)
fig.tight_layout(); fig.savefig(f"{OUT}/benefit_cause.pdf"); plt.close(fig)

# Final deck, slide 5: against a learned distance, one chart.
fig, ax = plt.subplots(figsize=(9.4, 3.9)); keys = list(comp); x = np.arange(len(keys)); w = 0.27
for j, (sname, col, lab) in enumerate([("plain", C["plain"], "plain"), ("both", C["both"], "length loss + residual"), ("plain + QRL", C["qrl"], "plain + QRL")]):
    v = [np.mean(comp[k][sname]) for k in keys]
    ax.bar(x + (j - 1) * (w + 0.02), v, w, color=col, label=lab)
    for i, u in enumerate(v):
        ax.text(x[i] + (j - 1) * (w + 0.02), u + 2, f"{u:.0f}", ha="center", fontsize=12, fontweight="bold", color="#14213D")
ax.set_xticks(x); ax.set_xticklabels(["AntMaze", "AntMaze,\nfar goals", "FourRoom,\nfar goals", "Cube", "Push-T"], fontsize=12.5)
ax.set_ylim(0, 112); ax.set_yticks([0, 50, 100]); ax.tick_params(axis="y", labelsize=11.5); ax.set_ylabel("tasks solved (%)", fontsize=12)
ax.legend(frameon=False, ncol=3, loc="lower left", bbox_to_anchor=(-0.01, 1.0), fontsize=11.5, columnspacing=1.4, handlelength=1.1)
fig.tight_layout(); fig.savefig(f"{OUT}/compare_one.pdf"); plt.close(fig)

# Candidate for slide 2 (Dec 17): the symptom itself. Share of the way to the goal that the planner's FIRST chosen plan leaves,
# from the real-task planner logs (50 evaluation tasks, planner seed 42). Plain: training seed 42 (the only one logged); length loss: 42-44.
AL = "/scratch/js16012/hjepa_home/results/diag/ambition_l2"
def first_left(name):
    v = []
    for ln in open(f"{AL}/{name}_fd2_p42.jsonl"):
        r = json.loads(ln)
        if r.get("steps_taken") == 0 and r.get("call_idx") == 0 and r.get("obs_goal_dist"):
            v.append((r["planned_final_to_goal"] / r["obs_goal_dist"]) ** 0.5)
    assert len(v) == 50, (name, len(v)); return float(np.median(v))
SF = {}
for e, pre in (("AntMaze", ""), ("FourRoom", "fourroom_"), ("Push-T", "pusht_"), ("Cube", "cube_")):
    SF[e] = {"plain": first_left(pre + "l2o_fixed2"), "length_loss": [first_left(pre + "l2o_rand_uni" + t) for t in ("", "_ts43", "_ts44")]}
out["first_plan_share_left"] = SF
fig, ax = plt.subplots(figsize=(5.2, 3.2)); envs = list(SF); x = np.arange(len(envs)); w = 0.36
a = [SF[e]["plain"] * 100 for e in envs]; b = [np.mean(SF[e]["length_loss"]) * 100 for e in envs]
ax.bar(x - w / 2 - 0.01, a, w, color=C["plain"], label="plain"); ax.bar(x + w / 2 + 0.01, b, w, color=C["length loss"], label="length loss")
for xi, (u, v) in enumerate(zip(a, b)):
    ax.text(xi - w / 2 - 0.01, u + 2, f"{u:.0f}", ha="center", fontsize=10, fontweight="bold"); ax.text(xi + w / 2 + 0.01, v + 2, f"{v:.0f}", ha="center", fontsize=10, fontweight="bold")
ax.set_xticks(x); ax.set_xticklabels(envs); ax.set_ylim(0, 100); ax.set_yticks([0, 50, 100]); ax.set_ylabel("way to the goal left\nby the first plan (%)")
ax.legend(frameon=False, ncol=2, loc="upper right", fontsize=9, handlelength=1.0, columnspacing=1.0)
fig.tight_layout(); fig.savefig(f"{OUT}/shortfall.pdf"); plt.close(fig)
# Slide 2: the same measure for the plain model only (the problem, before the fix), in the environment colours of the distance chart.
EC = {"AntMaze": "#5E16CA", "FourRoom": "#809C11", "Push-T": "#E82CE8", "Cube": "#9C2D11"}
fig, ax = plt.subplots(figsize=(4.6, 3.3)); a = [SF[e]["plain"] * 100 for e in envs]
ax.bar(x, a, 0.62, color=[EC[e] for e in envs])
for xi, u in enumerate(a): ax.text(xi, u + 2, f"{u:.0f}", ha="center", fontsize=11, fontweight="bold")
ax.set_xticks(x); ax.set_xticklabels(envs, fontsize=11); ax.set_ylim(0, 100); ax.set_yticks([0, 50, 100]); ax.set_ylabel("way to the goal left\nby the first plan (%)")
fig.tight_layout(); fig.savefig(f"{OUT}/shortfall_plain.pdf"); plt.close(fig)

json.dump(json.loads(json.dumps(out, default=float)), open(f"{OUT}/talk_numbers.json", "w"), indent=1)
for k, v in out["compare"].items():
    print(k, {s: round(float(np.mean(u)), 1) for s, u in v.items()})
print(out["cause"])
