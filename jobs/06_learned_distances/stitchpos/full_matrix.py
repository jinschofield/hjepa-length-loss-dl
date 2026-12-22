"""Dec 17: writes FULL_matrix.md (cell, method, per-seed, mean, job, status) and the paired bootstrap tests of Addendum 8. Light: yaml/json text only."""
import os, re, sys, time, json, subprocess, random
sys.path.insert(0, "/scratch/js16012/tmp/bypass/stitchpos")
from cells import *
SEEDS = (42, 43, 44)
def read(d, s):
    p = f"{d}/p{s}/metrics.yaml"
    if not os.path.exists(p): return None
    sr, succ, on = None, [], False
    for l in open(p):
        if l.startswith("success_rate:"): v = float(l.split()[1]); sr = v * 100 if v <= 1 else v
        elif l.startswith("episode_successes:"): on = True
        elif on and l.startswith("- "): succ.append(1.0 if l.strip()[2:].lower() == "true" else 0.0)
        elif on: on = False
    return sr, succ
def cellres(d):
    rs = [read(d, s) for s in SEEDS]; done = [r for r in rs if r]
    return {"per": [None if r is None else r[0] for r in rs], "mean": sum(r[0] for r in done) / len(done) if done else None, "n": len(done), "tasks": [r[1] for r in rs] if len(done) == 3 else None, "dir": d}
def boot(a, b, n=10000):
    if not a or not b or len({len(x) for x in a["tasks"] + b["tasks"]}) != 1: return None
    T = len(a["tasks"][0]); d = [100 * (sum(a["tasks"][s][t] for s in range(3)) - sum(b["tasks"][s][t] for s in range(3))) / 3 for t in range(T)]
    rng = random.Random(0); ms = sorted(sum(d[rng.randrange(T)] for _ in range(T)) / T for _ in range(n)); lo, hi = ms[int(.025 * n)], ms[int(.975 * n)]
    return sum(d) / T, lo, hi, ("beats" if lo > 0 else "beaten" if hi < 0 else "within spread")
try: sq = dict(l.split(None, 1) for l in subprocess.run(["squeue", "-u", "js16012", "-h", "-o", "%j %T"], capture_output=True, text=True, timeout=60).stdout.strip().splitlines() if l.strip())
except Exception: sq = {}
jobs = {}
if os.path.exists(D + "/state/jobs.tsv"):
    for l in open(D + "/state/jobs.tsv"):
        p = l.rstrip("\n").split("\t")
        if len(p) >= 2: jobs.setdefault(p[0], []).append(p[1])
qdone = {}
for l in open(D + "/queue.txt"):
    p = l.split("|")
    if len(p) >= 3:
        for f in p[2].split(): qdone[os.path.dirname(os.path.dirname(f))] = qdone.get(os.path.dirname(os.path.dirname(f)), []) + [p[0]]
def status(res, owner):
    names = sorted(set(qdone.get(res["dir"], [])))
    jid = ",".join(j for nme in names for j in jobs.get(nme, [])) or "-"
    if res["n"] == 3: return "done", jid
    st = [sq[nme] for nme in names if nme in sq]
    if st: return ("running" if "RUNNING" in st else "pending (queued)") + (f", {res['n']}/3 seeds done" if res["n"] else ""), jid
    if names: return ("partial " + str(res["n"]) + "/3, " if res["n"] else "") + "pending (feeder: waits for its head or a slot)", jid
    return (f"partial {res['n']}/3, " if res["n"] else "") + f"pending ({owner})", jid
fmt = lambda r: "/".join("-" if x is None else f"{x:.0f}" for x in r["per"]); mean = lambda r: "-" if r["mean"] is None else f"{r['mean']:.1f}" + ("" if r["n"] == 3 else f" ({r['n']} seeds)")
out = ["# FULL matrix: residual + length loss + stitched positives (sp_exp_q50)", "", f"Updated {time.strftime('%Y-%m-%d %H:%M')}. Training seed 42; planner seeds 42/43/44; 50 tasks; success %. Rule: stitchpos_prediction_dec16.md, Addendum 8.",
       "Paired test = FULL minus the row, bootstrap over tasks (95% interval). Baseline cells (a), (b), (d) belong to the matrix agent (bm16) unless stated.",
       "All heads (ours and QRL) use hindsight-relabelled goals from the training split. One training seed.", "FourRoom far: the no-head rows (a) and plain are CPU runs of the same far_c3 task (result tag cpu_c3; eval config equal to ours except device). The stitched head is in added mode only (weight 1, POW 2).", "", "| cell | method | per seed | mean | FULL minus row [95%] | verdict for FULL | job | status |", "|---|---|---|---|---|---|---|---|"]
summary = []
# Dec 17: extra reference rows on the FULL model (matrix agent's results). "replace" = the head replaces the level-2 goal cost; our head is added only, as filed.
EXTRA = {"FourRoom far (3 doors)": [("both + QRL, replace mode (bm16 far_c3_dc_qrl_rp1)", "far_c3_dc_qrl_rp1"), ("both + T2G, replace mode (bm16 far_c3_dc_t2g)", "far_c3_dc_t2g")]}
for key, (env, pre, cfg, tagb, ovr, nohead, one) in CELLS.items():
    res = {}
    for label, msuf, outk, owner in METHODS:
        tb = tagb if outk else (nohead or tagb); res[label] = (cellres(rdir(pre + msuf, tb, outk)), owner)
    for lab, tg in EXTRA.get(key, []): res[lab] = (cellres(f"{R}/{pre}{FULLM}_fd2/{tg}"), "bm16")
    F = res[METHODS[0][0]][0]
    for label, (r, owner) in res.items():
        st, jid = status(r, owner); b = boot(F, r) if (label != METHODS[0][0] and F["tasks"] and r["tasks"]) else None
        out.append(f"| {key} | {label} | {fmt(r)} | {mean(r)} | {'' if not b else f'{b[0]:+.1f} [{b[1]:+.1f}, {b[2]:+.1f}]'} | {'' if not b else b[3]} | {jid} | {st} |")
        if b: summary.append((key, label, b))
out += ["", "## Where FULL stands (completed pairs only)", ""] + ([f"- {k}: vs {l}: {b[0]:+.1f} [{b[1]:+.1f}, {b[2]:+.1f}] -> {b[3]}" for k, l, b in summary] or ["- no completed pair yet"])
# AntMaze: three models side by side, controls
out += ["", "## AntMaze: three models x head (normal / 5 cells)", "", "| model | head | normal per seed | normal | 5 cells per seed | 5 cells | status |", "|---|---|---|---|---|---|---|"]
REFS = {("l2o_fixed2", None): "42.0 / 8.7 (filed reference)", ("l2o_rand_uni", None): "51.3 / 4.7 (filed reference)", ("l2o_fact_uni_resid", None): "72.7 / 28.7 (filed reference)"}
for m, nm in (("l2o_fixed2", "plain"), ("l2o_rand_uni", "length loss"), ("l2o_fact_uni_resid", "residual + length loss")):
    for k in (None, "podreg", "podexp", "sp_reg_q50", "sp_exp_q50", "qrl"):
        a, b = cellres(rdir(m, "ant_l2_seg", k)), cellres(rdir(m, "ant_l2_seg_d5", k))
        if not a["n"] and not b["n"] and k not in ("sp_exp_q50", "podexp"): continue
        sa, _ = status(a, "-"); sb, _ = status(b, "-"); out.append(f"| {nm} | {k or 'none'} | {fmt(a)} | {mean(a)} | {fmt(b)} | {mean(b)} | {sa} / {sb}{'; ' + REFS[(m, k)] if (m, k) in REFS else ''} |")
out += ["", "Plain + QRL at 5 cells: 68.7 (66/72/68) from Cloud Bursting, not in this results tree.", "", "## Neighbour-source control (plain model, sp_exp loss; normal / 5 cells)", "", "| neighbours | normal per seed | normal | 5 cells per seed | 5 cells | status |", "|---|---|---|---|---|---|"]
for k, nm in (("sp_exp_q50", "(a) level-2 latent"), ("sp_exp_q50_l1", "(b) level-1 encoder output, rate matched"), ("sp_exp_q50_pix", "(b2) 16x16 pixels, rate matched"), ("sp_exp_q50_rand", "(c) random cross-episode"), ("podexp", "no stitched pairs")):
    a, b = cellres(rdir("l2o_fixed2", "ant_l2_seg", k)), cellres(rdir("l2o_fixed2", "ant_l2_seg_d5", k)); out.append(f"| {nm} | {fmt(a)} | {mean(a)} | {fmt(b)} | {mean(b)} | {status(a, '-')[0]} / {status(b, '-')[0]} |")
extra = D + "/FULL_matrix_notes.md"
if os.path.exists(extra): out += ["", open(extra).read().rstrip()]
open(D + "/FULL_matrix.md.tmp", "w").write("\n".join(out) + "\n"); os.replace(D + "/FULL_matrix.md.tmp", D + "/FULL_matrix.md")
