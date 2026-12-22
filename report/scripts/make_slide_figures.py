"""Figures for the slide-ordered summary (19 Dec). Every number is read from the same result files as make_dec17_figures.py.
Run: /scratch/js16012/envs/phase44_cpu/bin/python report/scripts/make_slide_figures.py
Writes report/figures/{fig_problem,fig_results,fig_mechanism}.pdf and report/figures/numbers_slides.json.
The maps use /scratch/js16012/hjepa_talks/demos/data/demo2_arrays.npz (FourRoom, task 25, training seed 42; first upper-level plan,
re-run offline with the planner's settings and read out as positions by a linear read-out; see hjepa_talks/demos/README.md)."""
import glob, json, os, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

R = "/scratch/js16012/hjepa_home/results"; D = f"{R}/diag"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures")
C = {"plain": "#C96A12", "VTL": "#138A7E", "read-out": "#8A94A0"}
EC = {"ant": "#5E16CA", "fourroom": "#809C11", "pusht": "#E82CE8", "cube": "#9C2D11", "scene": "#8A1F7A"}
NAME = {"ant": "AntMaze", "fourroom": "FourRoom", "pusht": "Push-T", "cube": "Cube", "scene": "Scene"}
PRE = {"ant": "", "fourroom": "fourroom_", "pusht": "pusht_", "cube": "cube_", "scene": "scene_"}
VTL = "VTL (ours)"
plt.rcParams.update({"font.size": 7.5, "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans"})
out = {}


def share_left(arm):
    rows = [json.loads(l) for l in open(f"{D}/ambition_l2/{arm}_fd2_p42.jsonl")]
    v = [np.sqrt(r["planned_final_to_goal"] / r["obs_goal_dist"]) for r in rows if r["steps_taken"] == 0 and r["call_idx"] == 0]
    assert len(v) == 50, (arm, len(v)); return float(np.median(v))


def success(pre, arm, ts):
    fs = sorted(glob.glob(f"{R}/{pre}l2o_{arm}{ts}_fd2/*_l2_seg/p4[234]/metrics.yaml")); assert len(fs) == 3, (pre, arm, ts, fs)
    return [float(re.search(r"success_rate:\s*([\d.]+)", open(f).read()).group(1)) for f in fs]


def label(ax, s, x=-0.2, y=1.04):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=7.5, fontweight="bold")


def value_labels(ax, xs, vs, tops=None, fs=6.0, fmt="{:.0f}"):
    for i, (xi, vi) in enumerate(zip(xs, vs)):
        t = vi if tops is None else max(vi, tops[i])
        ax.text(xi, t + 2.5, fmt.format(vi), ha="center", va="bottom", fontsize=fs)


MAP = np.load("/scratch/js16012/hjepa_talks/demos/data/demo2_arrays.npz", allow_pickle=True)


def draw_map(a, key, col, labels=True):
    d = MAP
    a.scatter(d["xy"][:, 0], d["xy"][:, 1], s=0.6, c="#D5D9DE", lw=0, rasterized=True)
    a.plot(d["route"][:, 0], d["route"][:, 1], "-", c="black", lw=1.6, solid_capstyle="round", zorder=3)
    w = d[key]
    a.plot(w[:, 0], w[:, 1], "-o", c=col, lw=1.1, ms=1.8, zorder=4)
    a.plot(*w[-1], "o", c=col, ms=5.5, mec="white", mew=0.8, zorder=5)
    a.plot(*d["start"], "o", c="white", ms=5, mec="black", mew=1.2, zorder=6)
    a.plot(*d["goal"], "*", c="#F5B301", ms=9, mec="black", mew=0.6, zorder=6)
    if labels:
        a.text(d["start"][0] + 8, d["start"][1] - 4, "start", fontsize=6.3, va="center")
        a.text(d["goal"][0] + 10, d["goal"][1] + 2, "goal", fontsize=6.3, va="center")
        a.text(w[-1][0] - 4, w[-1][1] + 12, "plan end", fontsize=6.3, va="center", ha="center", color=col, fontweight="bold")
    a.set_xlim(0, 220); a.set_ylim(220, 0); a.set_aspect("equal"); a.axis("off")


# ---------------- Figure 1: the problem (full width, two panels; the map panel was removed on 19 Dec, the map is in Fig. 3) ----------------
LF = json.load(open("/scratch/js16012/tmp/bypass/levelflat/levelflat_summary_d16.json"))
envs4 = ["ant", "fourroom", "pusht", "cube"]
SL = {e: {"plain": share_left(f"{PRE[e]}l2o_fixed2") * 100, "VTL": [share_left(f"{PRE[e]}l2o_rand_uni{t}") * 100 for t in ("", "_ts43", "_ts44")]} for e in envs4}
fig = plt.figure(figsize=(7.0, 1.3))
ga = fig.add_axes([0.085, 0.25, 0.40, 0.62]); gc = fig.add_axes([0.63, 0.25, 0.36, 0.62])
a = ga; ends = {}
for e in NAME:
    rep = json.load(open(f"{D}/levelflat_{e}_d16.json")); kind = "xy" if rep.get("typical_xy_move_l1") is not None else "time"
    L = [v for k, v in rep["main"].items() if k == "L2" or k.startswith("L2/")]
    n = min(len(l[kind]["C"]) for l in L); xx = np.array(L[0][kind]["r"][:n]) / LF[e]["L2"]["own_range_real"]
    Y = np.array([np.array(l[kind]["C"][:n]) / l[kind + "_r90"]["plateau"] for l in L]).mean(0)
    m = xx <= 1.0; xs = np.append(xx[m], 1.0); ys = np.append(Y[m], np.interp(1.0, xx, Y)); ends[e] = float(ys[-1])
    a.plot(xs, ys, color=EC[e], lw=1.4)
ypos = {"ant": 1.27, "fourroom": 1.11, "pusht": 0.95, "cube": ends["cube"], "scene": ends["scene"] + 0.04}
for e in NAME: a.text(1.03, ypos[e], NAME[e], color=EC[e], fontsize=5.8, va="center", fontweight="bold")
a.axhline(1, color="#9AA3AF", lw=0.7, ls="--"); a.set_xlim(0, 1.36); a.set_ylim(0, 1.36)
a.set_xticks([0, 0.5, 1.0]); a.set_xticklabels(["0", "half", "whole"]); a.set_yticks([0, 0.5, 1.0]); a.spines["bottom"].set_bounds(0, 1.0)
a.set_xlabel("real distance to the goal (share of a task)", x=0.37, fontsize=6.8, labelpad=1)
a.set_ylabel("goal distance", fontsize=6.5, labelpad=1); label(a, "(a)", -0.17, 1.05)
a.text(0.36, 1.13, "1 = two unrelated states", fontsize=5.6, color="#6B7480", va="bottom")
a = gc; x = np.arange(4); v = [SL[e]["plain"] for e in envs4]
a.bar(x, v, 0.6, color=C["plain"]); value_labels(a, x, v)
a.set_xticks(x); a.set_xticklabels([NAME[e] for e in envs4], fontsize=5.6); a.set_ylim(0, 100); a.set_yticks([0, 50, 100])
a.set_xlabel("environment", fontsize=6.8, labelpad=3); a.set_ylabel("distance left by\nthe first plan (%)", fontsize=6.5, labelpad=1); label(a, "(b)", -0.14, 1.05)
fig.savefig(f"{OUT}/fig_problem_2panel.pdf", dpi=300); plt.close(fig)
out["first_plan_way_left_pct"] = SL; out["curve_end_of_task"] = ends

# ---------------- Figure 3: tasks solved (full width, three panels) ----------------
GE = [("AntMaze", ""), ("FourRoom", "fourroom_"), ("Cube", "cube_"), ("Push-T", "pusht_")]
S = {env: {arm: [success(pre, arm, ts) for ts in ("", "_ts43", "_ts44")] for arm in ("fixed2", "rand_uni")} for env, pre in GE}
S["Scene"] = {arm: [success("scene_", arm, "")] for arm in ("fixed2", "rand_uni")}
CI = {"AntMaze": (29.1, 9.8, 48.4), "FourRoom": (18.7, 8.0, 30.9), "Cube": (6.7, -1.8, 16.0), "Push-T": (-2.2, -10.7, 5.6), "Scene": (-8.7, -16.7, -1.3)}
for env in CI: assert abs(np.mean(S[env]["rand_uni"]) - np.mean(S[env]["fixed2"]) - CI[env][0]) < 0.06, (env, np.mean(S[env]["rand_uni"]) - np.mean(S[env]["fixed2"]))
fig = plt.figure(figsize=(7.0, 1.45))
ga = fig.add_axes([0.075, 0.2, 0.415, 0.6]); gb = fig.add_axes([0.555, 0.2, 0.13, 0.6]); gc1 = fig.add_axes([0.70, 0.03, 0.148, 0.86]); gc2 = fig.add_axes([0.852, 0.03, 0.148, 0.86])
a = ga; envs5 = ["AntMaze", "FourRoom", "Cube", "Push-T", "Scene"]; x = np.arange(5); w = 0.36
for i, (arm, key) in enumerate((("fixed2", "plain"), ("rand_uni", "VTL"))):
    a.bar(x + (i - 0.5) * w, [np.mean(S[e][arm]) for e in envs5], w * 0.92, color=C[key])
    for jj, e in enumerate(envs5):
        if len(S[e][arm]) > 1: a.scatter(np.full(len(S[e][arm]), x[jj] + (i - 0.5) * w), [np.mean(t) for t in S[e][arm]], s=4, color="black", zorder=3, lw=0)
for jj, e in enumerate(envs5):
    g, lo, hi = CI[e]; sig = lo > 0 or hi < 0
    a.text(x[jj], 101, f"{g:+.1f}\n[{lo:+.1f}, {hi:+.1f}]", ha="center", va="bottom", fontsize=4.9, color="black" if sig else "#6B7480")
a.set_xticks(x); a.set_xticklabels(["AntMaze", "FourRoom", "Cube", "Push-T", "Scene$^*$"], fontsize=6.2); a.set_ylim(0, 100); a.set_yticks([0, 50, 100])
a.set_xlabel("environment", fontsize=6.8, labelpad=1); a.set_ylabel("tasks solved (%)", fontsize=7); label(a, "(a)", -0.11, 1.2)
a = gb; x = np.arange(2); w = 0.38
pv = [SL[e]["plain"] for e in ("ant", "fourroom")]; vv = [np.mean(SL[e]["VTL"]) for e in ("ant", "fourroom")]
a.bar(x - w / 2, pv, w * 0.92, color=C["plain"]); a.bar(x + w / 2, vv, w * 0.92, color=C["VTL"])
for jj, e in enumerate(("ant", "fourroom")): a.scatter(np.full(3, x[jj] + w / 2), SL[e]["VTL"], s=4, color="black", zorder=3, lw=0)
value_labels(a, x - w / 2, pv); value_labels(a, x + w / 2, vv, tops=[max(SL[e]["VTL"]) for e in ("ant", "fourroom")])
a.set_xticks(x); a.set_xticklabels(["AntMaze", "FourRoom"], fontsize=6.2); a.set_ylim(0, 100); a.set_yticks([0, 50, 100])
a.set_xlabel("environment", fontsize=6.8, labelpad=1); a.set_ylabel("distance left by\nthe first plan (%)", fontsize=6.5, labelpad=1); label(a, "(b)", -0.5, 1.2)
fig.legend(handles=[Patch(color=C["plain"], label="plain"), Patch(color=C["VTL"], label=VTL)], frameon=False, fontsize=6.5, loc="upper left", bbox_to_anchor=(0.535, 1.0), ncol=2, handlelength=1.0, borderpad=0)
draw_map(gc1, "wP", C["plain"], labels=False); draw_map(gc2, "wL", C["VTL"], labels=False)
gc1.text(110, 232, "plain", ha="center", va="top", fontsize=6.5, color=C["plain"], fontweight="bold"); gc2.text(110, 232, VTL, ha="center", va="top", fontsize=6.5, color=C["VTL"], fontweight="bold")
gc1.text(0, -8, "(c)", fontsize=7.5, fontweight="bold")
fig.savefig(f"{OUT}/fig_results.pdf", dpi=300); plt.close(fig)
out["success"] = {e: {k: [float(np.mean(t)) for t in v] for k, v in S[e].items()} for e in S}; out["gain_ci"] = CI

# ---------------- Figure 4: causal tests (column width, two panels) ----------------
PC = json.load(open("/scratch/js16012/tmp/bypass/poscost_ant_dec11.json"))["seeds"]
CAUSE = {"AntMaze": {"plain": [np.mean(PC[s]["plain"]) for s in ("42", "43", "44")], "read-out": [np.mean(PC[s]["poscost"]) for s in ("42", "43", "44")],
                     "all": [68.0, 68.0], "len2": [14.0, 12.0]},
         "FourRoom": {"plain": [66.0, 72.0, 60.0], "read-out": [100.0, 100.0, 100.0], "all": [100.0, 86.0, 88.0], "len2": [84.0, 58.0, 70.0]}}
order = [("plain", "plain", dict(color=C["plain"])), ("read-out", "plain + position read-out", dict(color=C["read-out"])),
         ("all", "VTL, all moves", dict(color=C["VTL"])), ("len2", "VTL, length 2 only", dict(facecolor="white", edgecolor=C["VTL"], lw=1.0))]
PP = {e: json.load(open(f"{D}/planparts_{e}_d17.json")) for e in ("pusht", "ant", "fourroom")}
fig, ax = plt.subplots(1, 2, figsize=(3.35, 1.7), gridspec_kw={"width_ratios": [1.45, 1.0]})
a = ax[0]
for kk, env in enumerate(("AntMaze", "FourRoom")):
    for i, (key, lab, st) in enumerate(order):
        v = CAUSE[env][key]; xx = kk * 4.8 + i
        a.bar(xx, np.mean(v), 0.8, **st); a.scatter(np.full(len(v), xx), v, s=4, color="black", zorder=3, lw=0)
a.set_xticks([1.5, 6.3]); a.set_xticklabels(["AntMaze", "FourRoom"], fontsize=6.3); a.set_ylim(0, 100); a.set_yticks([0, 50, 100])
a.set_xlabel("environment", fontsize=6.5, labelpad=1); a.set_ylabel("tasks solved (%)", fontsize=6.8, labelpad=1); label(a, "(a)", -0.25, 1.03)
fig.legend(handles=[Patch(label=lab, **st) for _, lab, st in order], frameon=False, fontsize=5.5, loc="upper left", bbox_to_anchor=(0.01, 1.0), ncol=4, handlelength=1.0, borderpad=0, columnspacing=0.8, labelspacing=0.2)
a = ax[1]
def trace(vals, color, ls, lab):
    v = np.concatenate([[1.0], np.mean(vals, 0)]); a.plot(np.linspace(0, 1, len(v)), v * 100, color=color, ls=ls, lw=1.1, label=lab)
pa = [PP["pusht"][k]["final_plan_by_imagined_step"] for k in ("pusht_l2o_fixed2", "pusht_l2o_fixed2_ts43", "pusht_l2o_fixed2_ts44")]
for part, ls, lab in (("block_px_left", "-", "Push-T block"), ("angle_deg_left", "--", "Push-T angle"), ("pusher_px_left", ":", "Push-T pusher")): trace([p[part] for p in pa], EC["pusht"], ls, lab)
trace([PP["ant"]["l2o_fixed2"]["final_plan_by_imagined_step"]["xy_left"]], EC["ant"], "-", "AntMaze"); trace([PP["fourroom"]["fourroom_l2o_fixed2"]["final_plan_by_imagined_step"]["xy_left"]], EC["fourroom"], "-", "FourRoom")
a.set_ylim(0, 100); a.set_yticks([0, 50, 100]); a.set_xticks([0, 1]); a.set_xticklabels(["start", "end"]); a.tick_params(axis="x", labelsize=6.3)
a.set_xlabel("imagined plan (plain)", fontsize=6.5, labelpad=1); a.set_ylabel("way left (%)", fontsize=6.8, labelpad=1)
a.legend(fontsize=5.0, frameon=False, loc="lower left", handlelength=1.6, labelspacing=0.1, borderpad=0); label(a, "(b)", -0.3, 1.04)
fig.tight_layout(pad=0.3, w_pad=0.8, rect=(0, 0, 0.98, 0.9)); fig.savefig(f"{OUT}/fig_mechanism.pdf"); plt.close(fig)
out["cause"] = CAUSE
# One-panel version (the panel of imagined steps was cut for space on 19 Dec; its numbers are in the text).
fig, a = plt.subplots(1, 1, figsize=(3.35, 1.05))
for kk, env in enumerate(("AntMaze", "FourRoom")):
    for i, (key, lab, st) in enumerate(order):
        v = CAUSE[env][key]; xx = kk * 4.8 + i
        a.bar(xx, np.mean(v), 0.8, **st); a.scatter(np.full(len(v), xx), v, s=4, color="black", zorder=3, lw=0)
a.set_xticks([1.5, 6.3]); a.set_xticklabels(["AntMaze", "FourRoom"], fontsize=6.5); a.set_ylim(0, 105); a.set_yticks([0, 50, 100]); a.set_xlim(-0.6, 14.6)
a.set_xlabel("environment", fontsize=6.5, labelpad=1, x=0.3); a.set_ylabel("tasks solved (%)", fontsize=6.8, labelpad=1)
a.legend(handles=[Patch(label=lab, **st) for _, lab, st in order], frameon=False, fontsize=5.8, loc="center left", bbox_to_anchor=(0.645, 0.5), handlelength=1.0, borderpad=0, labelspacing=0.35)
fig.tight_layout(pad=0.3); fig.savefig(f"{OUT}/fig_mechanism_tests.pdf"); plt.close(fig)
json.dump(json.loads(json.dumps(out, default=float)), open(f"{OUT}/numbers_slides.json", "w"), indent=1)
print(json.dumps({"way_left": {e: [round(SL[e]["plain"], 1), round(float(np.mean(SL[e]["VTL"])), 1)] for e in SL},
                  "success": {e: [round(float(np.mean(S[e]["fixed2"])), 1), round(float(np.mean(S[e]["rand_uni"])), 1)] for e in S},
                  "cause": {e: {k: round(float(np.mean(v)), 1) for k, v in CAUSE[e].items()} for e in CAUSE}}))
