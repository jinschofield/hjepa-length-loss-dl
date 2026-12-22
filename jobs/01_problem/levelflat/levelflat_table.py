"""Dec 16: tables + figure for diag_levelflat.py outputs.  numpy + matplotlib only (no torch).  usage: levelflat_table.py [TAG]"""
import json, os, sys, numpy as np
TAG = sys.argv[1] if len(sys.argv) > 1 else "d16"; D = "/scratch/js16012/hjepa_home/results/diag"; O = "/scratch/js16012/tmp/bypass/levelflat"
ENVS = ["ant", "fourroom", "pusht", "cube", "scene"]; NAME = {"ant": "AntMaze", "fourroom": "FourRoom", "pusht": "Push-T", "cube": "Cube", "scene": "Scene"}
RANGE = {"ant": (4, 18), "fourroom": (2, 24), "pusht": (2, 16), "cube": (2, 4), "scene": (2, 4)}          # planning range in level-1 steps: level 1 (hierarchical planner), level 2
EXP = {"ant": (0.74, 8.55), "fourroom": (12.5, 156.37)}                                                 # expert trips of the tasks (evaltraj h5): median xy move per level-1 step, median start-to-goal xy distance
TASK = {"pusht": 15, "cube": 4, "scene": 4}                                                              # task length in level-1 steps (goal offset / 5)
R = {e: json.load(open(f"{D}/levelflat_{e}_{TAG}.json")) for e in ENVS if os.path.exists(f"{D}/levelflat_{e}_{TAG}.json")}
def interp(cv, x): return float(np.interp(x, cv["r"], cv["C"])) if cv and len(cv["r"]) > 1 else float("nan")
def agg(block, prefix):
    """mean and range over seeds of the levels whose name starts with prefix: returns list of level dicts"""
    return [v for k, v in block.items() if k == prefix or k.startswith(prefix + "/")]
def stat(vals):
    v = [x for x in vals if x is not None and not np.isnan(x)]
    return (float(np.mean(v)), float(np.min(v)), float(np.max(v)), len(v)) if v else (float("nan"),) * 3 + (0,)
def fmt(s, p=2): return "n/a" if s[3] == 0 else (f"{s[0]:.{p}f}" if s[3] == 1 else f"{s[0]:.{p}f} [{s[1]:.{p}f}, {s[2]:.{p}f}]")
summary = {}; lines = []
for e, rep in R.items():
    xyenv = rep.get("typical_xy_move_l1") is not None; kind = "xy" if xyenv else "time"; unit = "level-1 moves (xy)" if xyenv else "level-1 steps (elapsed)"
    lines.append(f"\n## {NAME[e]}   real distance = {unit}; planning horizon: level 1 = {RANGE[e][0]}, level 2 = {RANGE[e][1]} level-1 steps" + (f"; expert trip: {EXP[e][0] / rep['typical_xy_move_l1']:.2f} moves per step, start to goal {EXP[e][1] / rep['typical_xy_move_l1']:.1f} moves" if xyenv else f"; task length {TASK[e]} steps"))
    lines.append("| level | seeds | plateau (x random pair) | r90 real | r90 own steps | still rising (top/mid) | rho near (<4) | rho far (>10) | C at L1 range / plateau | C at L2 range / plateau | own range / r90 | 1 L2-step before goal: latent left | real left |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    blocks = [("L1", rep["main"], "L1", 0), ("L2", rep["main"], "L2", 1)]
    if "three_level" in rep: blocks += [("L2 authors (3-level model)", rep["three_level"], "L2a", 1), ("L3 (3-level model)", rep["three_level"], "L3", 2)]
    summary[e] = {}
    for label, blk, pre, li in blocks:
        L = agg(blk, pre)
        if not L: continue
        own = L[0]["own_step_l1"]; rk = kind + "_r90"; rho = "rho_" + kind
        # planning ranges in the real unit: for xy envs convert steps to the median net xy move of validation pairs that many steps apart
        typ = rep.get("typical_xy_move_l1")
        def conv(steps): return (min(steps * EXP[e][0], EXP[e][1]) / typ) if xyenv else float(min(steps, TASK[e]) if steps > RANGE[e][0] else steps)   # range the level must score over: its horizon at expert speed, capped by the task's start-to-goal distance
        rng_own = {0: RANGE[e][0], 1: RANGE[e][1], 2: 20}[li] if not (pre == "L2a") else 4
        r90 = stat([l[rk].get("r90") for l in L]); plat = stat([l[rk].get("plateau") for l in L]); tom = stat([l[rk].get("top_over_mid") for l in L])
        c1 = stat([interp(l[kind], conv(RANGE[e][0])) / l[rk]["plateau"] for l in L]); c2 = stat([interp(l[kind], conv(RANGE[e][1])) / l[rk]["plateau"] for l in L])
        ratio = stat([conv(rng_own) / l[rk]["r90"] for l in L])
        ex = [rep["expert"][k] for k in rep.get("expert", {}) if (k == pre or k.startswith(pre + "/"))] if blk is rep["main"] else []
        lat2 = stat([x["before_goal"]["lat_2"] for x in ex]); real2 = stat([x["before_goal"]["real_2"] for x in ex])
        if not ex:                                                    # no expert trips: validation windows of the task length, 2 level-1 steps before the goal
            N = str([k for k in L[0]["trip"]][0]) if L[0]["trip"] else None
            if N:
                i = L[0]["trip"][N]["steps_left"].index(2.0) if 2.0 in L[0]["trip"][N]["steps_left"] else None
                if i is not None: lat2 = stat([l["trip"][N]["lat_by_step"][i] for l in L]); real2 = stat([(l["trip"][N].get("xy_frac_by_step") or l["trip"][N]["time_frac"])[i] for l in L])
        row = dict(seeds=len(L), plateau=plat, r90=r90, r90_own=tuple(x / own if i < 3 else x for i, x in enumerate(r90)), top_over_mid=tom, rho_near=stat([l[rho]["near"] for l in L]), rho_far=stat([l[rho]["far"] for l in L]),
                   c_l1range=c1, c_l2range=c2, range_over_r90=ratio, lat2=lat2, real2=real2, own_range_steps=rng_own, own_range_real=conv(rng_own))
        summary[e][label] = row
        lines.append(f"| {label} | {len(L)} | {fmt(plat)} | {fmt(r90, 1)} | {fmt(row['r90_own'], 1)} | {fmt(tom)} | {fmt(row['rho_near'])} | {fmt(row['rho_far'])} | {fmt(c1)} | {fmt(c2)} | {fmt(ratio, 1)} (range {row['own_range_real']:.1f}) | {fmt(lat2)} | {fmt(real2)} |")
    if xyenv:
        l = rep["main"]["L1"]; lines.append(f"  median net xy move of validation pairs: " + ", ".join(f"{t} steps = {interp({'r': l['xy_moves_by_time']['r'], 'C': l['xy_moves_by_time']['C']}, t):.1f} moves" for t in (2, 4, 8, 18, 24, 40)))
        for label, blk, pre, li in blocks:
            L = agg(blk, pre)
            if L: lines.append(f"  {label}: time-based (elapsed steps) r90 {fmt(stat([x['time_r90'].get('r90') for x in L]), 1)}, rho_time far {fmt(stat([x['rho_time']['far'] for x in L]))}; cross-episode xy pairs: r90 {fmt(stat([x['xy_cross_r90'].get('r90') for x in L]), 1)}, rho far {fmt(stat([x['rho_xy']['cross_far'] for x in L]))}")
open(f"{O}/levelflat_tables_{TAG}.md", "w").write("\n".join(lines) + "\n"); json.dump(summary, open(f"{O}/levelflat_summary_{TAG}.json", "w"), indent=1); print("\n".join(lines))

# ------------------------------------------------------------------ figure
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
C = {"L1": "#257de0", "L2": "#f47230", "L3": "#00b894", "L2a": "#ee7fac"}; LAB = {"L1": "level 1", "L2": "level 2", "L3": "level 3 (3-level model)", "L2a": "level 2, authors' (3-level model)"}
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#666666", "axes.labelcolor": "#191919", "xtick.color": "#666666", "ytick.color": "#666666", "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6})
fig, ax = plt.subplots(3, len(R), figsize=(3.1 * len(R), 7.6), squeeze=False)
def band(a, L, key, xk="r", yk="C", pre="L1", norm=False, ls="-"):
    xs = L[0][key][xk]; n = min(len(l[key][yk]) for l in L); Y = np.array([np.array(l[key][yk][:n]) / (l[key.split('_')[0] + "_r90"]["plateau"] if norm else 1.0) for l in L]); x = np.array(xs[:n])
    a.plot(x, Y.mean(0), color=C[pre], lw=2, ls=ls, label=LAB[pre]);
    if len(L) > 1: a.fill_between(x, Y.min(0), Y.max(0), color=C[pre], alpha=0.18, lw=0)
for c, (e, rep) in enumerate(R.items()):
    xyenv = rep.get("typical_xy_move_l1") is not None; kind = "xy" if xyenv else "time"
    sets = [("L1", rep["main"]), ("L2", rep["main"])] + ([("L2a", rep["three_level"]), ("L3", rep["three_level"])] if "three_level" in rep else [])
    # row 0: score against real distance (xy where known, else elapsed steps)
    a = ax[0, c]
    for pre, blk in sets:
        L = agg(blk, pre)
        if L: band(a, L, kind, pre=pre, ls="-" if blk is rep["main"] else "--")
    for pre, li in (("L1", 0), ("L2", 1)):
        x = summary[e][pre]["own_range_real"]; a.axvline(x, color=C[pre], lw=1, ls=":"); a.text(x, 0.03 + 0.07 * li, f" {LAB[pre]} range", color="#191919", fontsize=6.5, transform=a.get_xaxis_transform())
    a.axhline(1, color="#666666", lw=0.8); a.set_xscale("log"); a.set_ylim(0, 1.25); a.set_title(NAME[e], fontsize=10, color="#191919", loc="left")
    a.set_xlabel("real distance between two states\n(" + ("xy, in level-1 moves" if xyenv else "elapsed level-1 steps") + ")")
    if c == 0: a.set_ylabel("score / score of two random states"); a.legend(frameon=False, fontsize=6.5, loc="lower left", bbox_to_anchor=(0.0, 1.12), ncol=2)
    # row 1: elapsed-time curve, all envs on the same axis
    a = ax[1, c]
    for pre, blk in sets:
        L = agg(blk, pre)
        if L: band(a, L, "time", pre=pre, ls="-" if blk is rep["main"] else "--")
    for pre, li in (("L1", 0), ("L2", 1)): a.axvline(RANGE[e][li], color=C[pre], lw=1, ls=":")
    a.axhline(1, color="#666666", lw=0.8); a.set_xlim(0, 64); a.set_ylim(0, 1.25); a.set_xlabel("elapsed level-1 steps on the same trajectory")
    if c == 0: a.set_ylabel("score / score of two random states")
    # row 2: trip curve
    a = ax[2, c]; src = None
    for pre in ("L1", "L2"):
        ex = [v for k, v in rep.get("expert", {}).items() if k == pre or k.startswith(pre + "/")]
        if ex:
            n = min(len(x["binned"]["lat_frac"]) for x in ex); Y = np.array([x["binned"]["lat_frac"][:n] for x in ex]); x = np.array(ex[0]["binned"]["real_frac"][:n]); src = f"expert trips of the tasks (n={ex[0]['n_trips']})"
        else:
            L = agg(rep["main"], pre); N = sorted(L[0]["trip"], key=int)[-1]; t = L[0]["trip"][N]
            if "xy_binned" in t: n = min(len(l["trip"][N]["xy_binned"]["lat_frac"]) for l in L); Y = np.array([l["trip"][N]["xy_binned"]["lat_frac"][:n] for l in L]); x = np.array(t["xy_binned"]["real_frac"][:n])
            else: Y = np.array([l["trip"][N]["lat_by_step"] for l in L]); x = np.array(t["time_frac"])
            src = f"validation windows of {N} steps (n={t['n']})"
        o = np.argsort(x); a.plot(x[o], Y.mean(0)[o], color=C[pre], lw=2, marker="o", ms=3, label=LAB[pre])
        if len(Y) > 1: a.fill_between(x[o], Y.min(0)[o], Y.max(0)[o], color=C[pre], alpha=0.18, lw=0)
    a.plot([0, 1], [0, 1], color="#666666", lw=0.8, ls="--"); a.set_xlim(0, 1.05); a.set_ylim(0, 1.3); a.set_xlabel("real distance left / total\n" + src)
    if c == 0: a.set_ylabel("latent distance to goal / at start"); a.text(0.55, 0.45, "proportional", color="#666666", fontsize=6.5, rotation=38)
fig.suptitle("Goal distance per hierarchy level, plain model (band = 3 training seeds of level 2). Dotted lines: each level's planning range.", fontsize=9, color="#191919", x=0.01, ha="left")
fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(f"{O}/levelflat_{TAG}.pdf"); fig.savefig(f"{O}/levelflat_{TAG}.png", dpi=170); print("saved", f"{O}/levelflat_{TAG}.pdf")
