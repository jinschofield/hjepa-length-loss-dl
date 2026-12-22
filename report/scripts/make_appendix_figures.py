"""Figures and intervals for the supplementary material (report/appendix.tex). Every number is read from a result file.
Run: /scratch/js16012/envs/phase44_cpu/bin/python report/scripts/make_appendix_figures.py
Writes report/figures/appendix_expert_trips.pdf, report/figures/appendix_antmaze_distance.pdf and
report/figures/appendix_numbers.json (per-seed tables and the intervals that Appendix A quotes).
No torch. Reads metrics.yaml files and three diagnostic JSON files only."""
import json, os, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = "/scratch/js16012/hjepa_home/results"; B = "/scratch/js16012/burst_results"; D = f"{R}/diag"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures")
C = {"plain": "#C96A12", "length loss": "#138A7E", "no loss": "#8A94A0", "both": "#14213D"}  # the summary's colours
plt.rcParams.update({"font.size": 7.5, "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans"})
T = ("", "_ts43", "_ts44")
out = {}


def cell(d):
    """One result cell: per planner seed (42, 43, 44) the 50 task outcomes; None where a seed has no complete metrics file."""
    per = []
    for p in ("p42", "p43", "p44"):
        f = f"{d}/{p}/metrics.yaml"
        if not os.path.exists(f): per.append(None); continue
        blk = open(f).read().split("episode_successes:")[1].split("seeds:")[0]
        v = [x == "true" for x in re.findall(r"^- (true|false)", blk, re.M)]
        per.append(v if len(v) == 50 else None)
    return per


def rates(d): return [None if p is None else 100.0 * float(np.mean(p)) for p in cell(d)]
def task_mean(d):
    per = cell(d); assert all(p is not None for p in per), d
    return 100.0 * np.mean(np.array(per, float), 0)   # per task, mean over the three planner seeds


def paired_tasks(a, b, n=10000, seed=0):
    """mean(a) - mean(b) in points with a 95% percentile interval; paired bootstrap over the 50 tasks (one training seed)."""
    d = task_mean(a) - task_mean(b); rng = np.random.default_rng(seed)
    bs = d[rng.integers(0, 50, (n, 50))].mean(1)
    return [float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def hier(arm_a, arm_b, n=10000, seed=0):
    """Hierarchical bootstrap over training seeds, then tasks. arm_x: three cells (training seeds 42, 43, 44).
    Paired: the same seed labels and the same task draws for both arms. Unpaired: independent draws per arm."""
    A = np.array([task_mean(d) for d in arm_a]); Bm = np.array([task_mean(d) for d in arm_b]); rng = np.random.default_rng(seed)
    pair, unp = [], []
    for _ in range(n):
        s = rng.integers(0, 3, 3); t = rng.integers(0, 50, (3, 50))
        pair.append(np.mean([A[s[i], t[i]].mean() - Bm[s[i], t[i]].mean() for i in range(3)]))
        s2 = rng.integers(0, 3, 3); t2 = rng.integers(0, 50, (3, 50))
        unp.append(np.mean([A[s[i], t[i]].mean() for i in range(3)]) - np.mean([Bm[s2[i], t2[i]].mean() for i in range(3)]))
    g = A.mean(1) - Bm.mean(1); half = 4.3027 * g.std(ddof=1) / np.sqrt(3)   # t quantile, 2 degrees of freedom
    return {"gain": float(g.mean()), "per_seed_gain": [float(x) for x in g],
            "paired": [float(np.percentile(pair, 2.5)), float(np.percentile(pair, 97.5))],
            "unpaired": [float(np.percentile(unp, 2.5)), float(np.percentile(unp, 97.5))],
            "t_interval": [float(g.mean() - half), float(g.mean() + half)]}


# ---------- Appendix A: per-seed tables and intervals ----------
ENV = {"AntMaze": ("", "ant_l2_seg"), "FourRoom": ("fourroom_", "fourroom_l2_seg"), "Cube": ("cube_", "cube_l2_seg"), "Push-T": ("pusht_", "pusht_l2_seg")}
arms = {"plain": "l2o_fixed2", "length loss": "l2o_rand_uni", "no loss": "l2o_rand_uni_nd"}
out["success_3x3"] = {e: {a: [rates(f"{R}/{pre}{arm}{t}_fd2/{cfg}") for t in T] for a, arm in arms.items()} for e, (pre, cfg) in ENV.items()}
out["hierarchical_bootstrap"] = {e: hier([f"{R}/{pre}l2o_rand_uni{t}_fd2/{cfg}" for t in T], [f"{R}/{pre}l2o_fixed2{t}_fd2/{cfg}" for t in T]) for e, (pre, cfg) in ENV.items()}
out["hierarchical_bootstrap"]["AntMaze, no loss"] = hier([f"{R}/l2o_rand_uni_nd{t}_fd2/ant_l2_seg" for t in T], [f"{R}/l2o_fixed2{t}_fd2/ant_l2_seg" for t in T])
P = {
    "Scene, length loss - plain": (f"{R}/scene_l2o_rand_uni_fd2/scene_l2_seg", f"{R}/scene_l2o_fixed2_fd2/scene_l2_seg"),
    "Push-T pose cost - plain": (f"{R}/pusht_l2o_fixed2_fd2/pusht_l2_seg_poseblock1", f"{R}/pusht_l2o_fixed2_fd2/pusht_l2_seg"),
    "Push-T pose cost (block and pusher) - plain": (f"{R}/pusht_l2o_fixed2_fd2/pusht_l2_seg_poseall1", f"{R}/pusht_l2o_fixed2_fd2/pusht_l2_seg"),
    "Push-T pose cost on the length loss - length loss": (f"{R}/pusht_l2o_rand_uni_fd2/pusht_l2_seg_poseblock1", f"{R}/pusht_l2o_rand_uni_fd2/pusht_l2_seg"),
    "Cube, both - plain + T2G": (f"{R}/cube_l2o_fact_uni_resid_fd2/cube_l2_seg", f"{R}/cube_l2o_fixed2_fd2/cube_l2_seg_dc_t2g"),
    "AntMaze, both - plain + T2G": (f"{R}/l2o_fact_uni_resid_fd2/ant_l2_seg", f"{R}/l2o_fixed2_fd2/ant_l2_seg_dc_t2g"),
    "Push-T, both - plain + T2G": (f"{R}/pusht_l2o_fact_uni_resid_fd2/pusht_l2_seg", f"{R}/pusht_l2o_fixed2_fd2/pusht_l2_seg_dc_t2g"),
    "AntMaze single level, variable - fixed 5": (f"{R}/lewm_seg1_rf_fd5/ant_flat", f"{R}/lewm_seg1_fixed5_fd5/ant_flat"),
    "Push-T single level, variable - fixed 5": (f"{R}/pusht_lewm_seg1_rf_fd5/pusht_flat", f"{R}/pusht_lewm_seg1_fixed5_fd5/pusht_flat"),
    "FourRoom single level, variable - ordinary": (f"{B}/fourroom_lewm_seg1_rf/fourroom_flat", f"{B}/fourroom_lewm/fourroom_flat"),
    "FourRoom far, QRL replace (pow 1) - QRL added": (f"{R}/fourroom_l2o_fact_uni_resid_fd2/far_c3_dc_qrl_rp1", f"{R}/fourroom_l2o_fact_uni_resid_fd2/far_c3_dc_qrl"),
    "FourRoom far, QRL replace (pow 2) - QRL added": (f"{R}/fourroom_l2o_fact_uni_resid_fd2/far_c3_dc_qrl_rp2", f"{R}/fourroom_l2o_fact_uni_resid_fd2/far_c3_dc_qrl"),
    "FourRoom far, both + T2G - both": (f"{R}/fourroom_l2o_fact_uni_resid_fd2/far_c3_dc_t2g", f"{R}/fourroom_l2o_fact_uni_resid_fd2/cpu_c3"),
    "AntMaze 5 cells, plain + T2G - both + T2G": (f"{R}/l2o_fixed2_fd2/ant_l2_seg_d5_dc_t2g", f"{R}/l2o_fact_uni_resid_fd2/ant_l2_seg_d5_dc_t2g"),
}
P.update({
    "Push-T pose cost on the length loss - pose cost on plain": (f"{R}/pusht_l2o_rand_uni_fd2/pusht_l2_seg_poseblock1", f"{R}/pusht_l2o_fixed2_fd2/pusht_l2_seg_poseblock1"),
    "Push-T, plain + QRL - plain": (f"{R}/pusht_l2o_fixed2_fd2/pusht_l2_seg_dc_qrl", f"{R}/pusht_l2o_fixed2_fd2/pusht_l2_seg"),
    "Cube, plain + QRL - plain": (f"{R}/cube_l2o_fixed2_fd2/cube_l2_seg_dc_qrl", f"{R}/cube_l2o_fixed2_fd2/cube_l2_seg"),
    "AntMaze, plain + T2G - plain": (f"{R}/l2o_fixed2_fd2/ant_l2_seg_dc_t2g", f"{R}/l2o_fixed2_fd2/ant_l2_seg"),
    "FourRoom, plain + T2G - plain": (f"{R}/fourroom_l2o_fixed2_fd2/fourroom_l2_seg_dc_t2g", f"{R}/fourroom_l2o_fixed2_fd2/fourroom_l2_seg"),
    "AntMaze, both + QRL - both": (f"{R}/l2o_fact_uni_resid_fd2/ant_l2_seg_dc_qrl", f"{R}/l2o_fact_uni_resid_fd2/ant_l2_seg"),
    "AntMaze 5 cells, both + QRL - both": (f"{R}/l2o_fact_uni_resid_fd2/ant_l2_seg_d5_dc_qrl", f"{R}/l2o_fact_uni_resid_fd2/ant_l2_seg_d5"),
    "FourRoom far, both + QRL added - both": (f"{R}/fourroom_l2o_fact_uni_resid_fd2/far_c3_dc_qrl", f"{R}/fourroom_l2o_fact_uni_resid_fd2/cpu_c3"),
    "FourRoom far, both + T2G - both + QRL replace (pow 1)": (f"{R}/fourroom_l2o_fact_uni_resid_fd2/far_c3_dc_t2g", f"{R}/fourroom_l2o_fact_uni_resid_fd2/far_c3_dc_qrl_rp1"),
    "AntMaze 5 cells, plain + QRL at 10% of episodes - at 100% (Torch)": (f"{R}/l2o_fixed2_fd2/ant_l2_seg_d5_dc_qrl_f10", f"{R}/l2o_fixed2_fd2/ant_l2_seg_d5_dc_qrl"),
    "AntMaze, plain + QRL at 10% of episodes - at 100% (Torch)": (f"{R}/l2o_fixed2_fd2/ant_l2_seg_dc_qrl_f10", f"{R}/l2o_fixed2_fd2/ant_l2_seg_dc_qrl"),
    "AntMaze 5 cells at 10% of episodes, both + QRL - plain + QRL": (f"{R}/l2o_fact_uni_resid_fd2/ant_l2_seg_d5_dc_qrl_f10", f"{R}/l2o_fixed2_fd2/ant_l2_seg_d5_dc_qrl_f10"),
    "AntMaze, length-input ablation ts44: with input - without": (f"{R}/l2o_rand_uni_ts44_fd2/ant_l2_seg", f"{B}/l2o_rand_uni_ndi_ts44_fd2/ant_l2_seg_burst"),
    "AntMaze, length-input ablation ts42: with input - without": (f"{R}/l2o_rand_uni_fd2/ant_l2_seg", f"{B}/l2o_rand_uni_ndi_fd2/ant_l2_seg_burst"),
    "FourRoom end to end - frozen twin": (f"{B}/fourroom_e2e_rand_uni_bplain_fd2/fourroom_l2_seg", f"{B}/fourroom_l2o_rand_uni_lw_fd2/fourroom_l2_seg"),
})
FRF = f"{R}/fourroom_l2o_fact_uni_resid_fd2"   # FourRoom, three doors: the combination with the stitched head (full method) against each complete row
P.update({
    "FourRoom far, full method - both": (f"{FRF}/far_c3_dc_sp_exp_q50", f"{FRF}/cpu_c3"),
    "FourRoom far, full method - both + QRL added": (f"{FRF}/far_c3_dc_sp_exp_q50", f"{FRF}/far_c3_dc_qrl"),
    "FourRoom far, full method - both + QRL replace (pow 1)": (f"{FRF}/far_c3_dc_sp_exp_q50", f"{FRF}/far_c3_dc_qrl_rp1"),
    "FourRoom far, full method - both + T2G replace": (f"{FRF}/far_c3_dc_sp_exp_q50", f"{FRF}/far_c3_dc_t2g"),
    "FourRoom far, full method - plain": (f"{FRF}/far_c3_dc_sp_exp_q50", f"{R}/fourroom_l2o_fixed2_fd2/cpu_c3"),
})
out["fourroom_far_full_method_per_seed"] = rates(f"{FRF}/far_c3_dc_sp_exp_q50")
FRP = f"{R}/fourroom_l2o_fixed2_fd2"   # FourRoom, three doors: plain + QRL as the only cost (replace mode, power 1)
P.update({
    "FourRoom far, both + QRL replace - plain + QRL replace": (f"{FRF}/far_c3_dc_qrl_rp1", f"{FRP}/far_c3_dc_qrl_rp1"),
    "FourRoom far, plain + T2G replace - plain + QRL replace": (f"{FRP}/far_c3_dc_t2g", f"{FRP}/far_c3_dc_qrl_rp1"),
    "FourRoom far, both - plain + QRL replace": (f"{FRF}/cpu_c3", f"{FRP}/far_c3_dc_qrl_rp1"),
    "FourRoom far, plain + QRL replace - plain + QRL added (Bursting)": (f"{FRP}/far_c3_dc_qrl_rp1", f"{B}/fourroom_l2o_fixed2_fd2/far_c3_dc_qrl"),
    "FourRoom far, both + T2G replace - plain + T2G replace": (f"{FRF}/far_c3_dc_t2g", f"{FRP}/far_c3_dc_t2g"),
    "FourRoom far, full method - plain + QRL replace": (f"{FRF}/far_c3_dc_sp_exp_q50", f"{FRP}/far_c3_dc_qrl_rp1"),
})
out["fourroom_far_plain_qrl_replace_per_seed"] = rates(f"{FRP}/far_c3_dc_qrl_rp1")
# 19 Dec: FourRoom far goals at training seeds 43 and 44, and the new full-method cells (AntMaze six cells, Scene 160, FourRoom normal)
FR43, FR44 = f"{R}/fourroom_l2o_fact_uni_resid_ts43_fd2", f"{R}/fourroom_l2o_fact_uni_resid_ts44_fd2"
AF, AP = f"{R}/l2o_fact_uni_resid_fd2", f"{R}/l2o_fixed2_fd2"
SF, SP = f"{R}/scene_l2o_fact_uni_resid_fd2", f"{R}/scene_l2o_fixed2_fd2"
P.update({
    "FourRoom far ts43, both + T2G replace - plain + T2G replace": (f"{FR43}/far_c3_dc_t2g", f"{R}/fourroom_l2o_fixed2_ts43_fd2/far_c3_dc_t2g"),
    "FourRoom far ts44, both + T2G replace - both (Bursting)": (f"{FR44}/far_c3_dc_t2g", f"{B}/fourroom_l2o_fact_uni_resid_ts44_fd2/far_c3"),
    "FourRoom far ts43, plain + T2G replace - plain (Bursting)": (f"{R}/fourroom_l2o_fixed2_ts43_fd2/far_c3_dc_t2g", f"{B}/fourroom_l2o_fixed2_ts43_fd2/far_c3"),
    "AntMaze 6 cells, full method - both + QRL": (f"{AF}/ant_l2_seg_c6_dc_sp_exp_q50", f"{AF}/ant_l2_seg_c6_dc_qrl"),
    "AntMaze 6 cells, full method - plain + QRL": (f"{AF}/ant_l2_seg_c6_dc_sp_exp_q50", f"{AP}/ant_l2_seg_c6_dc_qrl"),
    "Scene 160, full method - both": (f"{SF}/scene_l2_seg_o160_dc_sp_exp_q50", f"{SF}/scene_l2_seg_o160"),
    "Scene 160, full method - both + QRL": (f"{SF}/scene_l2_seg_o160_dc_sp_exp_q50", f"{SF}/scene_l2_seg_o160_dc_qrl"),
    "Scene 160, full method - plain + QRL": (f"{SF}/scene_l2_seg_o160_dc_sp_exp_q50", f"{SP}/scene_l2_seg_o160_dc_qrl"),
    "Scene 160, full method - plain": (f"{SF}/scene_l2_seg_o160_dc_sp_exp_q50", f"{SP}/scene_l2_seg_o160"),
    "FourRoom normal, full method - both": (f"{FRF}/fourroom_l2_seg_dc_sp_exp_q50", f"{FRF}/fourroom_l2_seg"),
    "FourRoom normal, full method - both + QRL": (f"{FRF}/fourroom_l2_seg_dc_sp_exp_q50", f"{FRF}/fourroom_l2_seg_dc_qrl"),
    "FourRoom normal, full method - plain": (f"{FRF}/fourroom_l2_seg_dc_sp_exp_q50", f"{FRP}/fourroom_l2_seg"),
    "FourRoom far, full method - plain + stitched head": (f"{FRF}/far_c3_dc_sp_exp_q50", f"{FRP}/far_c3_dc_sp_exp_q50"),
    "AntMaze 7 cells, full method - both": (f"{AF}/ant_l2_seg_d7_dc_sp_exp_q50", f"{AF}/ant_l2_seg_d7"),
    "AntMaze 7 cells, full method - plain + QRL": (f"{AF}/ant_l2_seg_d7_dc_sp_exp_q50", f"{AP}/ant_l2_seg_d7_dc_qrl"),
    "AntMaze 7 cells, full method - plain": (f"{AF}/ant_l2_seg_d7_dc_sp_exp_q50", f"{AP}/ant_l2_seg_d7"),
    "Scene 80, full method - plain + stitched head": (f"{SF}/scene_l2_seg_o80_dc_sp_exp_q50", f"{SP}/scene_l2_seg_o80_dc_sp_exp_q50"),
})
out["per_seed_19dec"] = {k: rates(d) for k, d in {
    "FourRoom far ts42 both + T2G replace": f"{FRF}/far_c3_dc_t2g", "FourRoom far ts43 both + T2G replace": f"{FR43}/far_c3_dc_t2g",
    "FourRoom far ts44 both + T2G replace": f"{FR44}/far_c3_dc_t2g",
    "FourRoom far ts43 plain + T2G replace": f"{R}/fourroom_l2o_fixed2_ts43_fd2/far_c3_dc_t2g", "FourRoom far ts44 plain + T2G replace": f"{R}/fourroom_l2o_fixed2_ts44_fd2/far_c3_dc_t2g",
    "FourRoom far ts43 both (Torch)": f"{FR43}/far_c3", "FourRoom far ts44 both (Bursting)": f"{B}/fourroom_l2o_fact_uni_resid_ts44_fd2/far_c3",
    "FourRoom far ts43 plain (Bursting)": f"{B}/fourroom_l2o_fixed2_ts43_fd2/far_c3", "FourRoom far ts44 plain (Bursting)": f"{B}/fourroom_l2o_fixed2_ts44_fd2/far_c3",
    "FourRoom far plain + stitched head": f"{FRP}/far_c3_dc_sp_exp_q50",
    "AntMaze 6 cells full method": f"{AF}/ant_l2_seg_c6_dc_sp_exp_q50", "AntMaze 7 cells full method": f"{AF}/ant_l2_seg_d7_dc_sp_exp_q50",
    "AntMaze 6 cells plain + stitched head": f"{AP}/ant_l2_seg_c6_dc_sp_exp_q50",
    "Scene 160 full method": f"{SF}/scene_l2_seg_o160_dc_sp_exp_q50", "Scene 80 full method": f"{SF}/scene_l2_seg_o80_dc_sp_exp_q50",
    "FourRoom normal full method": f"{FRF}/fourroom_l2_seg_dc_sp_exp_q50",
    "Scene 80 plain + stitched head": f"{SP}/scene_l2_seg_o80_dc_sp_exp_q50",
}.items()}
for g in (100, 125, 150, 200): P[f"Push-T goals {g} steps, length loss - plain"] = (f"{R}/pusht_l2o_rand_uni_fd2/pusht_l2_seg_o{g}", f"{R}/pusht_l2o_fixed2_fd2/pusht_l2_seg_o{g}")
out["paired_task_bootstrap"] = {k: paired_tasks(a, b) for k, (a, b) in P.items()}

out["hierarchical_bootstrap"]["AntMaze, length loss + QRL - plain + QRL"] = hier([f"{R}/l2o_rand_uni{t}_fd2/ant_l2_seg_dc_qrl" for t in T], [f"{B}/l2o_fixed2{t}_fd2/ant_l2_seg_dc_qrl" for t in T])

# DROID, open-loop end distance (lower is better): the combination with a head, three training seeds, mean over planner seeds 1-3.
import csv
def droid(tag):
    v = []
    for sfx in T:
        c = [float(list(csv.reader(open(f"{R}/droid/droid_l2o_fact_uni_resid_idm{sfx}_fd3/{tag}/p{p}/eval.csv")))[1][0]) for p in (1, 2, 3)]
        v.append(float(np.mean(c)))
    return v
DR = {"no head": droid("droid_l2"), "stitched": droid("droid_l2_dcsp_sp"), "podexp": droid("droid_l2_dcsp_podexp"), "QRL": droid("droid_l2_dcsp_qrl"), "podreg": droid("droid_l2_dcsp_podreg")}
def tpair(a, b):
    d = np.array(a) - np.array(b); h = 4.3027 * d.std(ddof=1) / np.sqrt(3)
    return {"per_seed": [float(x) for x in d], "mean": float(d.mean()), "t_interval": [float(d.mean() - h), float(d.mean() + h)]}
out["droid_end_distance"] = {"per_seed": DR, "paired": {"stitched - no head": tpair(DR["stitched"], DR["no head"]), "QRL - no head": tpair(DR["QRL"], DR["no head"]),
                             "stitched - QRL": tpair(DR["stitched"], DR["QRL"]), "podexp - no head": tpair(DR["podexp"], DR["no head"]), "podreg - no head": tpair(DR["podreg"], DR["no head"])}}

# ---------- Figure: expert trips, planner's distance left against real distance left, per training recipe ----------
FP = {"AntMaze": ("ant", "a", 9, ""), "FourRoom": ("fourroom", "f", 8, "fourroom_")}
geo = {}
for env, (e, tag, n, pre) in FP.items():
    geo[env] = {a: [] for a in arms}
    for i in range(n):
        for name, v in json.load(open(f"{D}/farplan_{e}_{tag}{i}.json")).items():
            base = re.sub(r"_ts4[34]$", "", name[len(pre):])
            for a, arm in arms.items():
                if base == arm: geo[env][a].append({"seen": [v["geometry"][f"to_goal_{k}"] for k in (1, 2, 3, 4)], "real": [v["geometry"][f"xy_to_goal_{k}"] for k in (1, 2, 3, 4)]})
out["expert_trips"] = {env: {a: {"n_models": len(v), "real_left": [float(x) for x in np.mean([m["real"] for m in v], 0)], "planner_left": [float(x) for x in np.mean([m["seen"] for m in v], 0)],
                                 "planner_left_k1_per_model": [m["seen"][0] for m in v]} for a, v in d.items()} for env, d in geo.items()}
out["expert_trips_max_gap_between_recipes"] = {env: float(max(max(d[a]["planner_left"][k] for a in arms) - min(d[a]["planner_left"][k] for a in arms) for k in range(4))) for env, d in out["expert_trips"].items()}
MK = {"plain": ("o", "-"), "no loss": ("s", "--"), "length loss": ("^", ":")}
fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.25), sharey=True)
for a_, env in zip(ax, FP):
    a_.plot([0, 1], [0, 1], ls=(0, (4, 3)), lw=0.8, color="#9AA3AF"); a_.text(0.60, 0.50, "a distance that\ntracks progress", fontsize=6.3, color="#6B7480", rotation=0, ha="left", va="top")
    for arm in arms:
        d = out["expert_trips"][env][arm]; m, ls = MK[arm]
        a_.plot([0] + d["real_left"], [0] + d["planner_left"], marker=m, ms=4.2, mec="white", mew=0.7, lw=1.5, ls=ls, color=C[arm],
                label=f"{arm} ({d['n_models']} models)")
    for k in (1, 2, 3, 4):
        d = out["expert_trips"][env]["plain"]; a_.annotate(f"$k$={k}", (d["real_left"][k - 1], d["planner_left"][k - 1]), xytext=(9, -4) if k == 1 else (0, -12), textcoords="offset points", fontsize=6, ha="left" if k == 1 else "center", color="#3C4654")
    a_.set_xlim(0, 0.82); a_.set_ylim(0, 1.12); a_.set_xticks([0, 0.2, 0.4, 0.6, 0.8]); a_.set_yticks([0, 0.5, 1.0])
    a_.set_xlabel("share of the real distance left"); a_.set_title(env, fontsize=8, loc="left")
    a_.legend(frameon=False, fontsize=6.3, loc="lower right", handlelength=2.6, borderpad=0)
ax[0].set_ylabel("share of the planner's\ndistance left")
fig.tight_layout(pad=0.5, w_pad=1.2); fig.savefig(f"{OUT}/appendix_expert_trips.pdf"); plt.close(fig)

# ---------- Figure: AntMaze, tasks solved against goal distance (training seed 42) ----------
LINES = {
    "plain": {3: f"{R}/l2o_fixed2_fd2/ant_l2_seg", 5: f"{R}/l2o_fixed2_fd2/ant_l2_seg_d5", 6: f"{B}/l2o_fixed2_fd2/ant_l2_seg_c6_burst", 7: f"{R}/l2o_fixed2_fd2/ant_l2_seg_d7", 9: f"{B}/l2o_fixed2_fd2/ant_l2_seg_c9_burst"},
    "both": {3: f"{R}/l2o_fact_uni_resid_fd2/ant_l2_seg", 5: f"{R}/l2o_fact_uni_resid_fd2/ant_l2_seg_d5", 6: f"{B}/l2o_fact_uni_resid_fd2/ant_l2_seg_c6_burst", 7: f"{R}/l2o_fact_uni_resid_fd2/ant_l2_seg_d7", 9: f"{B}/l2o_fact_uni_resid_fd2/ant_l2_seg_c9_burst"},
    "plain + QRL": {3: f"{B}/l2o_fixed2_fd2/ant_l2_seg_dc_qrl", 5: f"{B}/l2o_fixed2_fd2/ant_l2_seg_d5_dc_qrl", 6: f"{R}/l2o_fixed2_fd2/ant_l2_seg_c6_dc_qrl", 7: f"{R}/l2o_fixed2_fd2/ant_l2_seg_d7_dc_qrl"},
    "both + QRL": {3: f"{R}/l2o_fact_uni_resid_fd2/ant_l2_seg_dc_qrl", 5: f"{R}/l2o_fact_uni_resid_fd2/ant_l2_seg_d5_dc_qrl", 6: f"{R}/l2o_fact_uni_resid_fd2/ant_l2_seg_c6_dc_qrl"},
    "length loss": {3: f"{R}/l2o_rand_uni_fd2/ant_l2_seg", 5: f"{R}/l2o_rand_uni_fd2/ant_l2_seg_d5", 7: f"{R}/l2o_rand_uni_fd2/ant_l2_seg_d7"},
    "residual": {3: f"{R}/l2o_fact_fixed2_resid_fd2/ant_l2_seg", 5: f"{R}/l2o_fact_fixed2_resid_fd2/ant_l2_seg_d5", 7: f"{R}/l2o_fact_fixed2_resid_fd2/ant_l2_seg_d7"},
}
dist = {k: {str(c): rates(d) for c, d in v.items()} for k, v in LINES.items()}
for k, v in dist.items():
    for c, r in v.items(): assert all(x is not None for x in r), (k, c, r)
out["antmaze_by_distance"] = dist
ST = {"plain": (C["plain"], "-", "o"), "both": (C["both"], "-", "s"), "plain + QRL": (C["plain"], (0, (4, 2)), "o"), "both + QRL": (C["both"], (0, (4, 2)), "s")}
fig, a_ = plt.subplots(figsize=(4.6, 2.3))
for k, (col, ls, m) in ST.items():
    xs = sorted(int(c) for c in dist[k]); mu = [np.mean(dist[k][str(c)]) for c in xs]
    a_.plot(xs, mu, ls=ls, marker=m, ms=4.2, mec="white", mew=0.7, lw=1.5, color=col, label=k)
    for c in xs: a_.scatter([c] * 3, dist[k][str(c)], s=4, color=col, alpha=0.45, lw=0, zorder=1)
    lx, ly = {"plain": (3.75, 21.0), "both": (4.15, 55.0), "plain + QRL": (7.15, 77.5), "both + QRL": (6.15, 41.0)}[k]
    a_.text(lx, ly, k, fontsize=6.3, color="#1F2733", va="center")
a_.set_xticks([3, 5, 6, 7, 9]); a_.set_xlim(2.7, 10.2); a_.set_ylim(-3, 100); a_.set_yticks([0, 25, 50, 75, 100])
a_.set_xlabel("goal distance (maze cells)"); a_.set_ylabel("tasks solved (%)")
a_.legend(frameon=False, fontsize=6.3, loc="upper right", handlelength=2.6, borderpad=0, ncol=2, columnspacing=1.0)
fig.tight_layout(pad=0.5); fig.savefig(f"{OUT}/appendix_antmaze_distance.pdf"); plt.close(fig)

json.dump(out, open(f"{OUT}/appendix_numbers.json", "w"), indent=1)
print("wrote appendix_expert_trips.pdf, appendix_antmaze_distance.pdf, appendix_numbers.json")
