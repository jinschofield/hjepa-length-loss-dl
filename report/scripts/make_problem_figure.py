"""Problem and cause figures for the DL summary (Dec 13). Every number is read from a result file, or copied from the
memory record named next to it where the run wrote no summary file.
Run: /scratch/js16012/envs/phase44_cpu/bin/python report/scripts/make_problem_figure.py
Writes report/figures/problem.pdf, report/figures/seeds.pdf and adds keys to report/figures/numbers.json."""
import glob, json, os, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = "/scratch/js16012/hjepa_home/results"
D = f"{R}/diag"
OUT = os.path.join(os.path.dirname(__file__), "..", "figures")
C = {"plain": "#C96A12", "length loss": "#138A7E", "read-out": "#2E6BD9", "len2": "#8A94A0", "ll_ref": "#7FC4BC"}
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans"})


def success(pre, arm, ts):
    fs = sorted(glob.glob(f"{R}/{pre}l2o_{arm}{ts}_fd2/*_l2_seg/p4[234]/metrics.yaml"))
    assert len(fs) == 3, (pre, arm, ts, fs)
    return [float(re.search(r"success_rate:\s*([\d.]+)", open(f).read()).group(1)) for f in fs]


def geom(files):
    """Expert trip, k macro-steps before the goal: share of the real distance left and share of the planner's distance left."""
    rs = [json.load(open(f"{D}/{f}"))[a]["geometry"] for f, a in files]
    real = [0.0] + [float(np.mean([r[f"xy_to_goal_{k}"] for r in rs])) for k in (1, 2, 3, 4)]
    seen = [0.0] + [float(np.mean([r[f"to_goal_{k}"] for r in rs])) for k in (1, 2, 3, 4)]
    return real, seen, [r["to_goal_1"] for r in rs], [r["xy_to_goal_1"] for r in rs]


G = {"AntMaze": geom([("farplan_ant_a0.json", "l2o_fixed2"), ("farplan_ant_a1.json", "l2o_fixed2_ts43"), ("farplan_ant_a2.json", "l2o_fixed2_ts44")]),
     "FourRoom": geom([("farplan_fourroom_f0.json", "fourroom_l2o_fixed2"), ("farplan_fourroom_f1.json", "fourroom_l2o_fixed2_ts43"),
                       ("farplan_fourroom_f2.json", "fourroom_l2o_fixed2_ts44")])}

# Tasks solved, 3 training x 3 planner seeds x 50 tasks.
ENVS = [("AntMaze", ""), ("FourRoom", "fourroom_"), ("Cube", "cube_"), ("Push-T", "pusht_")]
S = {env: {arm: [success(pre, arm, ts) for ts in ("", "_ts43", "_ts44")] for arm in ("fixed2", "rand_uni")} for env, pre in ENVS}
CI = {"AntMaze": (29.1, 8.7, 49.8), "FourRoom": (18.7, 6.7, 32.7), "Cube": (6.7, -3.6, 17.8), "Push-T": (-2.2, -12.0, 7.6)}  # hierarchical bootstrap, memory flat-goal-distance-mechanism (Dec 11)
for env, _ in ENVS:
    gain = np.mean(S[env]["rand_uni"]) - np.mean(S[env]["fixed2"])
    assert abs(gain - CI[env][0]) < 0.06, (env, gain)

# Causal tests, training seeds 42 / 43 / 44, mean over planner seeds.
PC = json.load(open("/scratch/js16012/tmp/bypass/poscost_ant_dec11.json"))["seeds"]
CAUSE = {
    "AntMaze": {"plain": [np.mean(PC[s]["plain"]) for s in ("42", "43", "44")],
                "read-out": [np.mean(PC[s]["poscost"]) for s in ("42", "43", "44")],
                "length loss": [np.mean(x) for x in S["AntMaze"]["rand_uni"]],
                "ll_ref": [68.0, 68.0], "len2": [14.0, 12.0]},   # training seeds 43/44, planner seed 42: results/l2o_rand_uni_ts4{3,4}_fd2/{ant_l2_seg,q2}/p42 (seed 42 q2 run incomplete)   # length-loss model in the code-swap run, all codes vs length-2 codes only (QUEUE_OVERRIDE), seed 42; memory Dec 7
    "FourRoom": {"plain": [66.0, 72.0, 60.0], "read-out": [100.0, 100.0, 100.0],   # planner seed 42, CPU (results/<arm>_fd2/wp, pc1); memory Dec 5
                 "length loss": [100.0, 86.0, 88.0], "ll_ref": [100.0, 86.0, 88.0], "len2": [84.0, 58.0, 70.0]},   # same protocol; len2 = whole stored set at its length-2 values (summary v1 swap table)
}

fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.25), gridspec_kw={"width_ratios": [0.85, 1.6, 1.25]})
a = ax[0]
for env, m in (("AntMaze", "o"), ("FourRoom", "s")):
    real, seen, _, _ = G[env]
    a.plot(real, seen, marker=m, ms=3.5, lw=1.4, color=C["plain"] if env == "AntMaze" else "#7A4A10", label=env)
a.plot([0, 1], [0, 1], ls="--", lw=0.8, color="#8A94A0", label="useful distance")
a.set_xlim(0, 0.8); a.set_ylim(0, 1.1)
a.set_xlabel("real distance left"); a.set_ylabel("planner's distance left")
a.set_title("(a) Flat goal distance", fontsize=8, loc="left")
a.legend(frameon=False, fontsize=6, loc="lower left", bbox_to_anchor=(0.28, 0.02), handlelength=1.5)

a = ax[1]
x = np.arange(4); w = 0.36
for i, (arm, lab) in enumerate((("fixed2", "plain"), ("rand_uni", "length loss"))):
    mu = [np.mean(S[e][arm]) for e, _ in ENVS]
    a.bar(x + (i - 0.5) * w, mu, w * 0.92, color=C[lab], label=lab)
    for j, (e, _) in enumerate(ENVS):
        a.scatter(np.full(3, x[j] + (i - 0.5) * w), [np.mean(t) for t in S[e][arm]], s=6, color="black", zorder=3, lw=0)
for j, (e, _) in enumerate(ENVS):
    g, lo, hi = CI[e]
    a.text(x[j], 101, f"{g:+.0f}\n[{lo:+.0f}, {hi:+.0f}]", ha="center", va="bottom", fontsize=5.3, color="black" if lo > 0 else "#8A94A0")
a.set_xticks(x); a.set_xticklabels([e for e, _ in ENVS], fontsize=5.6); a.set_ylim(0, 122); a.set_yticks([0, 25, 50, 75, 100]); a.set_ylabel("tasks solved (%)")
a.set_title("(b) Gain, 95% interval", fontsize=8, loc="left")

a = ax[2]
order = [("plain", "plain"), ("read-out", "plain + position read-out"), ("length loss", "length loss"), ("ll_ref", "length loss (code-swap run)"), ("len2", "same, length-2 codes only")]
for k, env in enumerate(("AntMaze", "FourRoom")):
    for i, (key, lab) in enumerate(order):
        v = CAUSE[env][key]; xx = k * 6.2 + i + (0.4 if i >= 3 else 0)
        a.bar(xx, np.mean(v), 0.8, color=C[key])
        a.scatter(np.full(len(v), xx), v, s=6, color="black", zorder=3, lw=0)
a.set_xticks([2.2, 8.4]); a.set_xticklabels(["AntMaze", "FourRoom"]); a.set_ylim(0, 105); a.set_ylabel("tasks solved (%)")
from matplotlib.patches import Patch
a.legend(handles=[Patch(color=C[k], label=l.replace("\n", " ")) for k, l in order], frameon=False, fontsize=6, loc="upper left",
         bbox_to_anchor=(1.0, 1.0))
a.set_title("(c) Causal tests", fontsize=8, loc="left")
fig.tight_layout(w_pad=0.6)
fig.savefig(f"{OUT}/problem.pdf")

nums = json.load(open(f"{OUT}/numbers.json")) if os.path.exists(f"{OUT}/numbers.json") else {}
nums["problem"] = {
    "seen_at_k1": {e: G[e][2] for e in G}, "real_at_k1": {e: G[e][3] for e in G},
    "success_3x3": {e: {"plain": float(np.mean(S[e]["fixed2"])), "length_loss": float(np.mean(S[e]["rand_uni"]))} for e, _ in ENVS},
    "gain_ci": CI, "cause": {e: {k: [float(t) for t in v] for k, v in CAUSE[e].items()} for e in CAUSE},
}
json.dump(nums, open(f"{OUT}/numbers.json", "w"), indent=1)
print(json.dumps(nums["problem"], indent=1))
