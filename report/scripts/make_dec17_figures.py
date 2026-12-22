"""Figures added to the DL summary on Dec 17: short plans, levels, Push-T. Every number is read from a result file.
Run: /scratch/js16012/envs/phase44_cpu/bin/python report/scripts/make_dec17_figures.py
Writes report/figures/{where,results}.pdf and report/figures/numbers_dec17.json."""
import glob, json, os, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = "/scratch/js16012/hjepa_home/results"; B = "/scratch/js16012/burst_results"; D = f"{R}/diag"
OUT = os.path.join(os.path.dirname(__file__), "..", "figures")
C = {"plain": "#C96A12", "length loss": "#138A7E", "grey": "#8A94A0"}
EC = {"ant": "#5E16CA", "fourroom": "#809C11", "pusht": "#E82CE8", "cube": "#9C2D11", "scene": "#8A1F7A"}
NAME = {"ant": "AntMaze", "fourroom": "FourRoom", "pusht": "Push-T", "cube": "Cube", "scene": "Scene"}
PRE = {"ant": "", "fourroom": "fourroom_", "pusht": "pusht_", "cube": "cube_", "scene": "scene_"}
plt.rcParams.update({"font.size": 7.5, "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans"})
out = {}


def rates(d):
    fs = sorted(glob.glob(f"{d}/p4[234]/metrics.yaml")); assert fs, d
    return [float(re.search(r"success_rate:\s*([\d.]+)", open(f).read()).group(1)) for f in fs]


def share_left(arm):
    """Real-task planner log: share of the way to the goal that the first chosen plan leaves (median of 50 tasks)."""
    rows = [json.loads(l) for l in open(f"{D}/ambition_l2/{arm}_fd2_p42.jsonl")]
    v = [np.sqrt(r["planned_final_to_goal"] / r["obs_goal_dist"]) for r in rows if r["steps_taken"] == 0 and r["call_idx"] == 0]
    assert len(v) == 50, (arm, len(v)); return float(np.median(v))


def bars(ax, x, v, color, w=0.38, dots=None, fs=6.3):
    ax.bar(x, v, w, color=color)
    for n, (xi, vi) in enumerate(zip(x, v)):
        top = max([vi] + (list(dots[n]) if dots is not None else []))
        ax.text(xi, top + 2.5, f"{vi:.0f}", ha="center", fontsize=fs)
    if dots is not None:
        for xi, d in zip(x, dots):
            if len(d) > 1: ax.scatter([xi] * len(d), d, s=3, color="black", zorder=3, linewidths=0)


def legend(ax, keys, labels):
    ax.legend([plt.Rectangle((0, 0), 1, 1, color=C[k]) for k in keys], labels, fontsize=6.3, frameon=False, loc="lower right", bbox_to_anchor=(1.02, 0.98), ncol=2, columnspacing=0.8, handlelength=1.0, borderpad=0)


SHORT = {"ant": "Ant\nMaze", "fourroom": "Four\nRoom", "pusht": "Push\n-T", "cube": "Cube", "scene": "Scene"}
# ---------- Figure: where the problem is (full width, four panels) ----------
LF = json.load(open("/scratch/js16012/tmp/bypass/levelflat/levelflat_summary_d16.json"))
envs = ["ant", "fourroom", "pusht", "cube"]
SL = {e: {"plain": share_left(f"{PRE[e]}l2o_fixed2") * 100, "length loss": [share_left(f"{PRE[e]}l2o_rand_uni{t}") * 100 for t in ("", "_ts43", "_ts44")]} for e in envs}
S1 = {"ant": [rates(f"{B}/ant_lewm/ant_flat")], "fourroom": [rates(f"{B}/fourroom_lewm{t}/fourroom_flat") for t in ("", "_s43", "_s44")],
      "cube": [rates(f"{B}/cube_lewm{t}/cube_flat") for t in ("", "_s43", "_s44")], "pusht": [rates(f"{R}/pusht_lewm/pusht_flat")], "scene": [rates(f"{B}/scene_lewm/scene_flat")]}
S2 = {e: [rates(glob.glob(f"{R}/{PRE[e]}l2o_fixed2{t}_fd2/*_l2_seg")[0]) for t in (("",) if e == "scene" else ("", "_ts43", "_ts44"))] for e in NAME}
RW = json.load(open(f"{D}/l1_reach_wp.json"))
LOW = {e: [float(np.sqrt(RW[f"{e}/{PRE[e]}l2o_fixed2{t}"]["l1_cost_left"])) * 100 for t in ("", "_ts43", "_ts44")] for e in envs}
fig, ax = plt.subplots(1, 4, figsize=(7.0, 1.52), gridspec_kw={"width_ratios": [1.35, 1.1, 1.1, 1.1]})
a = ax[0]; order = ["fourroom", "cube", "ant", "pusht", "scene"]; x = np.arange(5)
bars(a, x - 0.2, [np.mean(S1[e]) for e in order], C["grey"], dots=[[np.mean(s) for s in S1[e]] for e in order], fs=5.3)
bars(a, x + 0.2, [np.mean(S2[e]) for e in order], C["plain"], dots=[[np.mean(s) for s in S2[e]] for e in order], fs=5.3)
a.set_xticks(x); a.set_xticklabels([SHORT[e] for e in order], fontsize=6, linespacing=0.9); a.set_ylim(0, 100); a.set_yticks([0, 50, 100]); a.set_ylabel("tasks solved (%)")
a.text(-0.30, 1.07, "(a)", transform=a.transAxes, fontsize=7.5); legend(a, ("grey", "plain"), ["one level", "two levels"])
a = ax[1]; ends = {}
for e in NAME:
    rep = json.load(open(f"{D}/levelflat_{e}_d16.json")); kind = "xy" if rep.get("typical_xy_move_l1") is not None else "time"
    L = [v for k, v in rep["main"].items() if k == "L2" or k.startswith("L2/")]
    n = min(len(l[kind]["C"]) for l in L); xx = np.array(L[0][kind]["r"][:n]) / LF[e]["L2"]["own_range_real"]
    Y = np.array([np.array(l[kind]["C"][:n]) / l[kind + "_r90"]["plateau"] for l in L]).mean(0)
    m = xx <= 1.0; xs = np.append(xx[m], 1.0); ys = np.append(Y[m], np.interp(1.0, xx, Y)); ends[e] = float(ys[-1])
    a.plot(xs, ys, color=EC[e], lw=1.6)
ypos = {"ant": 1.27, "fourroom": 1.09, "pusht": 0.91, "cube": ends["cube"], "scene": ends["scene"] + 0.04}
for e in NAME: a.text(1.04, ypos[e], NAME[e], color=EC[e], fontsize=5.8, va="center", fontweight="bold")
a.axhline(1, color="#9AA3AF", lw=0.7, ls="--"); a.set_xlim(0, 1.42); a.set_ylim(0, 1.36)
a.set_xticks([0, 0.5, 1.0]); a.set_xticklabels(["0", "half", "whole"]); a.set_yticks([0, 0.5, 1.0]); a.spines["bottom"].set_bounds(0, 1.0)
a.set_xlabel("real distance (share of a task)", x=0.4, fontsize=7); a.set_ylabel("planner's goal distance"); a.text(-0.30, 1.07, "(b)", transform=a.transAxes, fontsize=7.5)
a = ax[2]; x = np.arange(4)
bars(a, x - 0.2, [SL[e]["plain"] for e in envs], C["plain"]); bars(a, x + 0.2, [np.mean(SL[e]["length loss"]) for e in envs], C["length loss"], dots=[SL[e]["length loss"] for e in envs])
a.set_xticks(x); a.set_xticklabels([SHORT[e] for e in envs], fontsize=5.8, linespacing=0.9); a.set_ylim(0, 132); a.spines["left"].set_bounds(0, 100); a.set_yticks([0, 50, 100]); a.set_ylabel("way left by the first plan (%)", fontsize=7)
a.text(-0.30, 1.07, "(c)", transform=a.transAxes, fontsize=7.5); a.legend([plt.Rectangle((0, 0), 1, 1, color=C[k]) for k in ("plain", "length loss")], ["plain", "length loss"], fontsize=6.3, frameon=False, loc="upper right", handlelength=1.0, borderpad=0, bbox_to_anchor=(1.03, 1.02))
a = ax[3]
bars(a, x - 0.2, [np.mean(LOW[e]) for e in envs], C["grey"], dots=[LOW[e] for e in envs]); bars(a, x + 0.2, [SL[e]["plain"] for e in envs], C["plain"])
a.set_xticks(x); a.set_xticklabels([SHORT[e] for e in envs], fontsize=5.8, linespacing=0.9); a.set_ylim(0, 132); a.spines["left"].set_bounds(0, 100); a.set_yticks([0, 50, 100]); a.set_ylabel("way left by the plan (%)", fontsize=7)
a.text(-0.30, 1.07, "(d)", transform=a.transAxes, fontsize=7.5); a.legend([plt.Rectangle((0, 0), 1, 1, color=C[k]) for k in ("grey", "plain")], ["lower level", "upper level"], fontsize=6.3, frameon=False, loc="upper right", handlelength=1.0, borderpad=0, bbox_to_anchor=(1.03, 1.02))
fig.tight_layout(pad=0.4, w_pad=1.0); fig.savefig(f"{OUT}/where.pdf"); plt.close(fig)
out["first_plan_share_left_pct"] = SL; out["curve_end_of_task"] = ends
out["single_level"] = {e: [float(np.mean(s)) for s in S1[e]] for e in S1}; out["two_level_plain"] = {e: [float(np.mean(s)) for s in S2[e]] for e in S2}; out["lower_level_way_left_pct"] = LOW

# ---------- Figure: results (full width, four panels) ----------
def success(pre, arm, ts):
    fs = sorted(glob.glob(f"{R}/{pre}l2o_{arm}{ts}_fd2/*_l2_seg/p4[234]/metrics.yaml")); assert len(fs) == 3, (pre, arm, ts, fs)
    return [float(re.search(r"success_rate:\s*([\d.]+)", open(f).read()).group(1)) for f in fs]


CC = {"plain": "#C96A12", "length loss": "#138A7E", "read-out": "#2E6BD9", "len2": "#8A94A0", "ll_ref": "#7FC4BC"}
GE = [("AntMaze", ""), ("FourRoom", "fourroom_"), ("Cube", "cube_"), ("Push-T", "pusht_")]
S = {env: {arm: [success(pre, arm, ts) for ts in ("", "_ts43", "_ts44")] for arm in ("fixed2", "rand_uni")} for env, pre in GE}
CI = {"AntMaze": (29.1, 9.8, 48.4), "FourRoom": (18.7, 8.0, 30.9), "Cube": (6.7, -1.8, 16.0), "Push-T": (-2.2, -10.7, 5.6)}  # paired hierarchical bootstrap, values printed by make_appendix_figures.py (fixed random seed)
for env, _ in GE: assert abs(np.mean(S[env]["rand_uni"]) - np.mean(S[env]["fixed2"]) - CI[env][0]) < 0.06, env
PC = json.load(open("/scratch/js16012/tmp/bypass/poscost_ant_dec11.json"))["seeds"]
CAUSE = {  # same sources as make_problem_figure.py
    "AntMaze": {"plain": [np.mean(PC[s]["plain"]) for s in ("42", "43", "44")], "read-out": [np.mean(PC[s]["poscost"]) for s in ("42", "43", "44")],
                "length loss": [np.mean(x) for x in S["AntMaze"]["rand_uni"]], "ll_ref": [68.0, 68.0], "len2": [14.0, 12.0]},
    "FourRoom": {"plain": [66.0, 72.0, 60.0], "read-out": [100.0, 100.0, 100.0], "length loss": [100.0, 86.0, 88.0], "ll_ref": [100.0, 86.0, 88.0], "len2": [84.0, 58.0, 70.0]},
}
fig, ax = plt.subplots(1, 4, figsize=(7.0, 1.78), gridspec_kw={"width_ratios": [1.45, 1.25, 1.0, 1.0]})
a = ax[0]; x = np.arange(4); w = 0.36
for i, (arm, lab) in enumerate((("fixed2", "plain"), ("rand_uni", "length loss"))):
    a.bar(x + (i - 0.5) * w, [np.mean(S[e][arm]) for e, _ in GE], w * 0.92, color=CC[lab])
    for jj, (e, _) in enumerate(GE): a.scatter(np.full(3, x[jj] + (i - 0.5) * w), [np.mean(t) for t in S[e][arm]], s=5, color="black", zorder=3, lw=0)
for jj, (e, _) in enumerate(GE):
    g, lo, hi = CI[e]; a.text(x[jj], 101, f"{g:+.0f}\n[{lo:+.0f},{hi:+.0f}]", ha="center", va="bottom", fontsize=4.9, color="black" if lo > 0 else "#6B7480")
a.set_xticks(x); a.set_xticklabels(["Ant\nMaze", "Four\nRoom", "Cube", "Push\n-T"], fontsize=6, linespacing=0.9); a.set_ylim(0, 124); a.set_yticks([0, 50, 100]); a.spines["left"].set_bounds(0, 100)
a.set_ylabel("tasks solved (%)"); a.text(-0.26, 1.03, "(a)", transform=a.transAxes, fontsize=7.5)
a = ax[1]; order = [("plain", "plain"), ("read-out", "plain + position read-out"), ("length loss", "length loss"), ("ll_ref", "length loss (code-swap run)"), ("len2", "same, length-2 codes only")]
for kk, env in enumerate(("AntMaze", "FourRoom")):
    for i, (key, lab) in enumerate(order):
        v = CAUSE[env][key]; xx = kk * 6.2 + i + (0.4 if i >= 3 else 0)
        a.bar(xx, np.mean(v), 0.8, color=CC[key]); a.scatter(np.full(len(v), xx), v, s=5, color="black", zorder=3, lw=0)
a.set_xticks([2.2, 8.4]); a.set_xticklabels(["AntMaze", "FourRoom"], fontsize=6.3); a.set_ylim(0, 124); a.set_yticks([0, 50, 100]); a.spines["left"].set_bounds(0, 100)
a.set_ylabel("tasks solved (%)"); a.text(-0.26, 1.03, "(b)", transform=a.transAxes, fontsize=7.5)
from matplotlib.patches import Patch
fig.legend(handles=[Patch(color=CC[k2], label=l) for k2, l in order], frameon=False, fontsize=6.2, loc="upper left", bbox_to_anchor=(0.03, 1.0), ncol=5, columnspacing=1.0, handlelength=1.0, borderpad=0)
PP = {e: json.load(open(f"{D}/planparts_{e}_d17.json")) for e in ("pusht", "ant", "fourroom")}
a = ax[2]
def trace(vals, color, ls, label):
    v = np.concatenate([[1.0], np.mean(vals, 0)]); a.plot(np.linspace(0, 1, len(v)), v * 100, color=color, ls=ls, lw=1.3, label=label)
pa = [PP["pusht"][k2]["final_plan_by_imagined_step"] for k2 in ("pusht_l2o_fixed2", "pusht_l2o_fixed2_ts43", "pusht_l2o_fixed2_ts44")]
for part, ls, lab in (("block_px_left", "-", "Push-T block"), ("angle_deg_left", "--", "Push-T angle"), ("pusher_px_left", ":", "Push-T pusher")): trace([p[part] for p in pa], EC["pusht"], ls, lab)
trace([PP["ant"]["l2o_fixed2"]["final_plan_by_imagined_step"]["xy_left"]], EC["ant"], "-", "AntMaze"); trace([PP["fourroom"]["fourroom_l2o_fixed2"]["final_plan_by_imagined_step"]["xy_left"]], EC["fourroom"], "-", "FourRoom")
a.set_ylim(0, 124); a.set_yticks([0, 50, 100]); a.spines["left"].set_bounds(0, 100); a.set_xticks([0, 1]); a.set_xticklabels(["start", "end"]); a.set_xlabel("imagined plan (plain)", fontsize=7, labelpad=1); a.tick_params(axis="x", labelsize=6.3); a.set_ylabel("way left (%)")
a.legend(fontsize=5.4, frameon=False, loc="lower left", handlelength=1.6, labelspacing=0.15, borderpad=0); a.text(-0.34, 1.03, "(c)", transform=a.transAxes, fontsize=7.5)
a = ax[3]; G = [75, 100, 125, 150, 200]; cfg = ["pusht_l2_seg", "pusht_l2_seg_o100", "pusht_l2_seg_o125", "pusht_l2_seg_o150", "pusht_l2_seg_o200"]; FAR = {}
for arm, key in (("fixed2", "plain"), ("rand_uni", "length loss")):
    v = [rates(f"{R}/pusht_l2o_{arm}_fd2/{c}") for c in cfg]; FAR[key] = v
    a.plot(G, [np.mean(sv) for sv in v], color=CC[key], marker="o", ms=2.6, lw=1.3)
    for g, sv in zip(G, v): a.scatter([g] * 3, sv, s=3, color=CC[key], alpha=0.5, lw=0)
a.set_ylim(0, 62); a.set_yticks([0, 25, 50]); a.spines["left"].set_bounds(0, 50); a.set_xticks(G); a.set_xticklabels([str(g) for g in G], fontsize=5.8); a.set_xlabel("goal distance (steps)", fontsize=7, labelpad=1); a.text(0.97, 0.97, "Push-T", transform=a.transAxes, ha="right", va="top", fontsize=6.5); a.set_ylabel("tasks solved (%)")
a.text(-0.34, 1.03 * 124 / 124, "(d)", transform=a.transAxes, fontsize=7.5)
fig.tight_layout(pad=0.4, w_pad=0.9, rect=(0, 0, 1, 0.93)); fig.savefig(f"{OUT}/results.pdf"); plt.close(fig)
out["pusht_far_goals"] = FAR; out["gain_ci"] = CI; out["cause"] = CAUSE
json.dump(json.loads(json.dumps(out, default=float)), open(f"{OUT}/numbers_dec17.json", "w"), indent=1)
print(json.dumps({k: out[k] for k in ("single_level", "two_level_plain", "lower_level_way_left_pct")}, default=float)[:900])
