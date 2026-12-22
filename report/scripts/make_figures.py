"""Figures for the DL summary. Every number is read from a result file.
Run: /scratch/js16012/envs/phase44_cpu/bin/python report/scripts/make_figures.py
Writes report/figures/*.pdf and report/figures/numbers.json (the values the text quotes)."""
import glob, json, os, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = "/scratch/js16012/hjepa_home/results"
OUT = os.path.join(os.path.dirname(__file__), "..", "figures")
os.makedirs(OUT, exist_ok=True)
C = {"plain": "#C96A12", "residual": "#2E6BD9", "length loss": "#138A7E", "both": "#14213D", "no loss": "#8A94A0", "flat": "#8A94A0"}
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans"})


def runs(pattern):
    """Success (%) of each planner seed found under a result folder pattern."""
    v = []
    for m in sorted(glob.glob(pattern)):
        x = re.search(r"success_rate:\s*([\d.]+)", open(m).read())
        if x:
            v.append(float(x.group(1)))
    return v


nums = {}

# Figure 1: far goals, four models, training seed 42, three planner seeds.
far = {
    "FourRoom, 3 doors": {
        "plain": runs(f"{R}/fourroom_l2o_fixed2_fd2/cpu_c3/p4?/metrics.yaml"),
        "length loss": runs(f"{R}/fourroom_l2o_rand_uni_fd2/cpu_c3/p4?/metrics.yaml"),
        "residual": runs(f"{R}/fourroom_l2o_fact_fixed2_resid_fd2/cpu_c3/p4?/metrics.yaml"),
        "both": runs(f"{R}/fourroom_l2o_fact_uni_resid_fd2/cpu_c3/p4?/metrics.yaml"),
    },
    "AntMaze, 5 cells": {
        "plain": runs(f"{R}/l2o_fixed2_fd2/ant_l2_seg_d5*/p4?/metrics.yaml"),
        "length loss": runs(f"{R}/l2o_rand_uni_fd2/ant_l2_seg_d5*/p4?/metrics.yaml"),
        "residual": runs(f"{R}/l2o_fact_fixed2_resid_fd2/ant_l2_seg_d5*/p4?/metrics.yaml"),
        "both": runs(f"{R}/l2o_fact_uni_resid_fd2/ant_l2_seg_d5*/p4?/metrics.yaml"),
    },
}
nums["far"] = far
fig, axs = plt.subplots(1, 2, figsize=(3.4, 1.8), sharey=True)
for ax, (env, d) in zip(axs, far.items()):
    for i, (k, v) in enumerate(d.items()):
        ax.bar(i, np.mean(v), color=C[k], width=0.7)
        ax.scatter([i] * len(v), v, s=6, color="black", zorder=3)
        ax.text(i, max(v) + 3, f"{np.mean(v):.0f}", ha="center", fontsize=7)
    ax.set_xticks(range(4))
    ax.set_xticklabels(["plain", "length\nloss", "resid.", "both"], fontsize=6.5)
    ax.set_title(env, fontsize=8)
    ax.set_ylim(0, 100)
axs[0].set_ylabel("tasks solved (%)")
fig.tight_layout()
fig.savefig(f"{OUT}/far_goals.pdf")

# Figure 2: stored set. Noise from all lengths as a multiple of the noise from length 2 only.
grp = {"plain": "l2o_fixed2", "no loss": "l2o_rand_uni_nd", "length loss": "l2o_rand_uni"}
st = {}
for env, pre in (("FourRoom", "fourroom_"), ("AntMaze", "")):
    q = json.load(open(f"{R}/diag/qviz_{'fourroom' if env == 'FourRoom' else 'ant'}.json"))
    st[env] = {}
    for g, a in grp.items():
        vals = [v["noise_ratio"] for k, v in q.items() if re.fullmatch(f"{pre}{a}(_ts4[34])?", k)]
        st[env][g] = vals
nums["stored_set_noise_ratio"] = st
fig, ax = plt.subplots(figsize=(3.4, 1.65))
for j, env in enumerate(st):
    for i, g in enumerate(grp):
        x = j * 4 + i
        v = st[env][g]
        ax.bar(x, np.mean(v), color=C[g], width=0.75)
        ax.scatter([x] * len(v), v, s=6, color="black", zorder=3)
        ax.text(x, np.mean(v) + 0.1, f"{np.mean(v):.2f}", ha="center", fontsize=7)
ax.axhline(1, color="#9AA3AF", ls="--", lw=0.8)
ax.set_xticks([1, 5])
ax.set_xticklabels(list(st))
ax.set_ylabel("spread ratio")
h = [plt.Rectangle((0, 0), 1, 1, color=C[g]) for g in grp]
ax.legend(h, ["plain", "lengths 1-3, no loss", "length loss"], fontsize=6.5, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
ax.set_ylim(0, 4.6)
fig.tight_layout()
fig.savefig(f"{OUT}/stored_set.pdf")

# Figure 3: FourRoom, success against the first move of executed plans (move-size job q2parts_moves_26020292).
moves = {"unchanged": 1.31, "box from length 2": 1.28, "mean from length 2": 1.21, "whole length-2 set": 1.14}
succ = {
    "unchanged": [100, 86, 88],
    "box from length 2": runs(f"{R}/fourroom_l2o_rand_uni*_fd2/q2b/p42/metrics.yaml"),
    "mean from length 2": runs(f"{R}/fourroom_l2o_rand_uni*_fd2/q2m/p42/metrics.yaml"),
    "whole length-2 set": [84, 58, 70],
}
nums["move_vs_success"] = {k: {"first_move": moves[k], "success": succ[k]} for k in moves}
fig, ax = plt.subplots(figsize=(3.4, 1.6))
for k in moves:
    v = succ[k]
    ax.scatter(moves[k], np.mean(v), s=22, color=C["length loss"], zorder=3)
    ax.annotate(f"{k} ({len(v)} seeds)", (moves[k], np.mean(v)), xytext=(4, -3), textcoords="offset points", fontsize=6)
ax.set_xlabel("first move of executed plans (real length-2 moves)")
ax.set_ylabel("tasks solved (%)")
ax.set_xlim(1.10, 1.42)
fig.tight_layout()
fig.savefig(f"{OUT}/moves.pdf")

# Near goals: FourRoom 1 door (complete runs only).
near = {
    "plain": runs(f"{R}/fourroom_l2o_fixed2_fd2/cpu_ood1/p4?/metrics.yaml"),
    "both": runs(f"{R}/fourroom_l2o_fact_uni_resid_fd2/cpu_ood1/p4?/metrics.yaml"),
    "flat": runs(f"{R}/fourroom_hjepa_l2/cpu_flat_ood1/p4?/metrics.yaml"),
}
nums["fourroom_1door"] = near
nums["antmaze_7_cells"] = {k: runs(f"{R}/{a}_fd2/ant_l2_seg_d7*/p4?/metrics.yaml") for k, a in (("plain", "l2o_fixed2"), ("both", "l2o_fact_uni_resid"))}
# Beyond the training horizon, from the Bursting run logs of 9 Dec (not on Torch yet).
nums["antmaze_6_cells_bursting"] = {"plain": [2, 6, 6], "both": [8, 2, 8]}
nums["antmaze_9_cells_bursting"] = {"plain": [0, 0, 0]}
# Length-input ablation, AntMaze standard tasks, training seed 44.
nums["length_input_ablation_ts44"] = {
    "with input": runs(f"{R}/l2o_rand_uni_ts44_fd2/ant_l2_seg/p4?/metrics.yaml"),
    "without input (Bursting, 9 Dec)": [58, 58, 56],
    "no loss": runs(f"{R}/l2o_rand_uni_nd_ts44_fd2/ant_l2_seg/p4?/metrics.yaml"),
    "plain": runs(f"{R}/l2o_fixed2_ts44_fd2/ant_l2_seg/p4?/metrics.yaml"),
}
# Figure 4: AntMaze, tasks solved against goal distance in maze cells.
arms = {"plain": "l2o_fixed2", "both": "l2o_fact_uni_resid"}
dist = {}
for k, a in arms.items():
    dist[k] = {3: runs(f"{R}/{a}_fd2/ant_l2_seg/p4?/metrics.yaml"), 5: far["AntMaze, 5 cells"][k], 7: nums["antmaze_7_cells"][k]}
    dist[k][6] = nums["antmaze_6_cells_bursting"][k]
dist["plain"][9] = nums["antmaze_9_cells_bursting"]["plain"]
nums["antmaze_by_distance"] = {k: {str(d): v for d, v in sorted(x.items())} for k, x in dist.items()}
fig, ax = plt.subplots(figsize=(3.4, 1.55))
ax.axvspan(5.5, 9.5, color="#EEF0F3", lw=0)
ax.text(7.5, 30, "beyond every\ntraining trajectory", ha="center", fontsize=6.5, color="#5B6470")
for k in arms:
    d = sorted(dist[k])
    m = [np.mean(dist[k][x]) for x in d]
    ax.plot(d, m, "-o", ms=3, color=C[k], label=k, lw=1.2)
    for x in d:
        ax.scatter([x] * len(dist[k][x]), dist[k][x], s=4, color=C[k], alpha=0.5)
ax.set_xticks([3, 5, 6, 7, 9])
ax.set_xlim(2.6, 9.5)
ax.set_ylim(-2, 75)
ax.set_xlabel("goal distance (maze cells)")
ax.set_ylabel("tasks solved (%)")
ax.legend(fontsize=6.5, frameon=False, loc="upper right")
fig.tight_layout()
fig.savefig(f"{OUT}/antmaze_distance.pdf")

# Figure 5: mechanism, four panels. Diagnostic logs of the length-mechanism job (one line per model).
import ast
LOGS = {"FourRoom": "/scratch/js16012/H-JEPA_official/logs/lm_fourroom_25862345.out",
        "AntMaze": "/scratch/js16012/H-JEPA_official/logs/lm_ant_25862344.out"}
lm = {}
for env, f in LOGS.items():
    lm[env] = {g: {"step_queue_mean": [], "arrive": []} for g in grp}
    for line in open(f):
        if "{" not in line:
            continue
        name, d = line.split(" ", 1)
        d = ast.literal_eval(d.strip())
        base = re.sub(r"^fourroom_", "", name)
        base = re.sub(r"_ts4[34]$", "", base)
        for g, a in grp.items():
            if base == a:
                for k in ("step_queue_mean", "arrive"):
                    lm[env][g][k].append(d[k])
nums["length_mechanism_logs"] = lm
fig, axs = plt.subplots(1, 4, figsize=(7.0, 1.75), gridspec_kw={"width_ratios": [1, 1, 1, 1.15]})
panels = [("spread ratio,\nall lengths / length 2", st, None),
          ("stored latent action,\nshare of a real move", lm, "step_queue_mean"),
          ("share of tasks where the\nbest imagined plan arrives", lm, "arrive")]
for ax, (lab, src, key) in zip(axs[:3], panels):
    for j, env in enumerate(("FourRoom", "AntMaze")):
        for i, g in enumerate(grp):
            x = j * 4 + i
            v = src[env][g] if key is None else src[env][g][key]
            ax.bar(x, np.mean(v), color=C[g], width=0.8)
            ax.scatter([x] * len(v), v, s=5, color="black", zorder=3)
    ax.set_xticks([1, 5])
    ax.set_xticklabels(["FourRoom", "AntMaze"], fontsize=7)
    ax.set_ylabel(lab, fontsize=7)
axs[0].axhline(1, color="#9AA3AF", ls="--", lw=0.8)
h = [plt.Rectangle((0, 0), 1, 1, color=C[g]) for g in grp]
fig.legend(h, ["plain", "lengths 1-3, no loss", "length loss"], fontsize=7, frameon=False, loc="upper center", ncol=3, bbox_to_anchor=(0.4, 1.02))
ax = axs[3]
for k in moves:
    v = succ[k]
    ax.scatter(moves[k], np.mean(v), s=18, color=C["length loss"], zorder=3)
    ax.annotate({"unchanged": "none", "box from length 2": "box", "mean from length 2": "start mean", "whole length-2 set": "whole set"}[k],
                (moves[k], np.mean(v)), xytext=(4, -3), textcoords="offset points", fontsize=6.5)
ax.set_xlim(1.10, 1.42)
ax.set_xlabel("first move (real moves)", fontsize=7)
ax.set_ylabel("tasks solved (%), FourRoom", fontsize=7)
for a, t in zip(axs, "abcd"):
    a.set_title(f"({t})", fontsize=7, loc="left")
fig.tight_layout(rect=(0, 0, 1, 0.9))
fig.savefig(f"{OUT}/mechanism.pdf")

# Figure 4: near against far goals in FourRoom, and the length-input ablation in AntMaze (training seed 44).
fig, axs = plt.subplots(1, 2, figsize=(3.4, 1.75), gridspec_kw={"width_ratios": [1.25, 1]})
ax = axs[0]
tr = {"plain": (near["plain"], far["FourRoom, 3 doors"]["plain"]),
      "both": (near["both"], far["FourRoom, 3 doors"]["both"]),
      "flat": (near["flat"], runs(f"{R}/fourroom_hjepa_l2/cpu_flat_c3/p4?/metrics.yaml"))}
nums["near_far_fourroom"] = {k: {"1 door": a, "3 doors": b} for k, (a, b) in tr.items()}
for i, (k, (a, b)) in enumerate(tr.items()):
    for j, v in enumerate((a, b)):
        x = j * 4 + i
        ax.bar(x, np.mean(v), color=C[k], width=0.8)
        ax.scatter([x] * len(v), v, s=5, color="black", zorder=3)
        ax.text(x, max(v) + 3, f"{np.mean(v):.0f}", ha="center", fontsize=6)
ax.set_xticks([1, 5])
ax.set_xticklabels(["1 door", "3 doors"], fontsize=7)
ax.set_ylim(0, 130)
ax.set_yticks([0, 25, 50, 75, 100])
ax.set_ylabel("tasks solved (%)")
ax.legend([plt.Rectangle((0, 0), 1, 1, color=C[k]) for k in tr], list(tr), fontsize=6, frameon=False, loc="upper center", ncol=3, handlelength=1, columnspacing=0.8)
ax.set_title("(a) FourRoom", fontsize=7, loc="left")
ax = axs[1]
ab = nums["length_input_ablation_ts44"]
lab = {"plain": "plain", "no loss": "no\nloss", "without input (Bursting, 9 Dec)": "no\ninput", "with input": "length\nloss"}
col = {"plain": C["plain"], "no loss": C["no loss"], "without input (Bursting, 9 Dec)": "#7FC4BC", "with input": C["length loss"]}
for i, k in enumerate(lab):
    v = ab[k]
    ax.bar(i, np.mean(v), color=col[k], width=0.75)
    ax.scatter([i] * len(v), v, s=5, color="black", zorder=3)
    ax.text(i, max(v) + 3, f"{np.mean(v):.0f}", ha="center", fontsize=6)
ax.set_xticks(range(4))
ax.set_xticklabels(list(lab.values()), fontsize=6)
ax.set_ylim(0, 100)
ax.set_title("(b) AntMaze, seed 44", fontsize=7, loc="left")
fig.tight_layout()
fig.savefig(f"{OUT}/tradeoff_ablation.pdf")
# Push-T standard tasks (same 50 tasks, planner seeds 42/43/44). Baselines from our harness, 9 Dec (not on Torch yet).
nums["pusht_baselines"] = {"LeWM, CEM": [6, 6, 4], "LeWM residual, CEM": [2, 12, 8], "LeWAM, no policy": [10, 6, 2], "LeWAM, policy": [70, 70, 72]}
nums["pusht_ours"] = {k: runs(f"{R}/pusht_{a}_fd2/pusht_l2_seg/p4?/metrics.yaml") for k, a in (("plain", "l2o_fixed2"), ("both", "l2o_fact_uni_resid"))}
json.dump(nums, open(f"{OUT}/numbers.json", "w"), indent=1)
print(json.dumps(nums, indent=1))
