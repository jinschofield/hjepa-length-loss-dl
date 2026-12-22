"""Dec 17 (droid16): STATUS.md from the result files (csv / json only; safe on the login node).  python status.py > STATUS.md"""
import csv, glob, json, os, subprocess, time
import numpy as np
D = "/scratch/js16012/tmp/bypass/droid16"; R = "/scratch/js16012/hjepa_home/results/droid"; M = "/scratch/js16012/baselines/distance_droid/runs/main"
sfx = lambda s: "" if s == 42 else f"_ts{s}"
JOB = {}
for l in open(f"{D}/jobs.txt"):
    w = l.split()
    for t in w:
        if t.startswith("--job-name="): JOB[t[11:]] = w[0]
q = subprocess.run(["squeue", "-h", "-u", os.environ.get("USER", ""), "-o", "%i %j %T"], capture_output=True, text=True).stdout.split("\n")
LIVE = {l.split()[0]: l.split()[2] for l in q if l.strip()}
st = lambda name: f"{JOB.get(name, '-')} ({LIVE.get(JOB.get(name, ''), 'ended')})"


def endd(model, s, sub):
    v = []
    for p in (1, 2, 3):
        f = f"{R}/{model}{sfx(s)}_fd3/{sub}/p{p}/eval.csv"
        if not os.path.exists(f): return None
        v.append(float(list(csv.reader(open(f)))[1][0]))
    return float(np.mean(v))


def row(name, seeds, vals, job, unit=""):
    done = [s for s, v in zip(seeds, vals) if v is not None]; got = [v for v in vals if v is not None]
    state = "complete" if len(done) == len(seeds) else ("PENDING" if not done else "PARTIAL: missing " + ",".join(str(s) for s in seeds if s not in done))
    val = " / ".join("pending" if v is None else f"{v:.3f}" for v in vals) + (f" ; mean {np.mean(got):.3f}" if got else "")
    print(f"| {name} | {','.join(map(str, done)) or '-'} | {val} | {job} | {state} |")


HDR = "| row | seeds done | value (per seed ; mean) | job (queue state) | state |\n|---|---|---|---|---|"
print(f"# droid16 status ({time.strftime('%F %T %Z')})\n\nPre-registration: /scratch/js16012/tmp/bypass/droid_strengthen_prediction_dec16.md. Tables: `code/rank_table.py main|ood` (login node), `table_cpu.sbatch` (Tasks 1 and 4).\n")
print("## DISTCOST planner-cost path on the DROID eval: WORKS (yes)\n\nEvidence: logs/d16_t4_ev42_26897909.out. The 1-clip GPU smoke printed the hook lines `distance head: qrl ... encoder hash 0d20f387...` and `distance cost: level 2 weight 1.0 pow 2.0 only 0 | goal cost mean 713.7 | start-goal head distance 4.214 | head term mean 223.9 | shapes (1, 4) (1, 4)`, then wrote eval.csv. check_head.py: head hash = twin level-2 encoder hash, input 384-d, level 2 stride 3 window 1, gradient reaches the plan end. Needs: head trained on the planner model's own level-2 latents (plan/cache, plan/heads), `DISTCOST_LIB=/scratch/js16012/baselines/distance_droid/code/heads.py`, checkpoint with `enc_hash` (code/train_droid_ood.py writes it; the unchanged train_droid.py does not, and the hook then fails with KeyError). Launcher: t4_eval.sbatch.\n")
print("## Task 1: end distance, four variants, training seeds 42-47 (lower is better)\n\n" + HDR); S6 = [42, 43, 44, 45, 46, 47]
for n, m, j in (("plain", "droid_l2o_fixed3_idm", "26874830"), ("length loss", "droid_l2o_rand_uni_idm", "26874831"), ("residual", "droid_l2o_fact_fixed3_resid_idm", "26874714, 26874829"), ("both (ours)", "droid_l2o_fact_uni_resid_idm", "26874832")):
    row(n, S6, [endd(m, s, "droid_l2") for s in S6], j + " (ended)")
print("\n## Task 4: end distance, plain planner + learned-distance head in the level-2 cost (added, weight 1, POW 2), training seeds 42-44\n\n" + HDR); S3 = [42, 43, 44]
jobs4 = ", ".join(st(f"d16_t4_ev{s}") for s in S3)
row("plain (reference)", S3, [endd("droid_l2o_fixed3_idm", s, "droid_l2") for s in S3], "-"); row("both, ours (reference)", S3, [endd("droid_l2o_fact_uni_resid_idm", s, "droid_l2") for s in S3], "-")
for k in ("qrl", "crl", "t2g", "podreg", "hilp"): row(f"plain + {k}", S3, [endd("droid_l2o_fixed3_idm", s, f"droid_l2_dc_{k}") for s in S3], jobs4)
row("plain + t2g native (head only, POW 1)", S3, [endd("droid_l2o_fixed3_idm", s, "droid_l2_dc_t2g_p1o1") for s in S3], jobs4)


def jv(root, rep, k, s, key, split="val"):
    f = f"{root}/{rep}/{k}_s{s}.json"
    if not os.path.exists(f): return None
    m = json.load(open(f)); return (m["val"] if split == "val" else m["val_extra"][split])[key]


print("\n## Task 2: ranking, anch 33-128 (goal-anchored Spearman), head seeds 42-44, 64 validation episodes\n\n" + HDR)
j2 = f"{st('d16_t2_s43')}, {st('d16_t2_s44')}, {st('d16_t2_hilp42')}, fill {st('d16_t2_fill')}"
for rep in ("pca16", "pca64", "full", "hist4", "nuis1536", "l2"):
    for k in ("qrl", "crl", "t2g", "hilp", "podsig", "podreg"): row(f"{rep} / {k}", S3, [jv(M, rep, k, s, "anch_long") for s in S3], j2 if rep == "pca16" and k == "qrl" else "as above")
print("\nKnown gap: nuis1536 podreg s43 and nuis1536 t2g s44 ran out of GPU memory at start-up (six concurrent 1536-d heads on a 44 GB L40S; the Dec 13 runs used five). Rerun = d16_t2_fill, two processes.\n")
print("## Task 3: held-out labs (CLVR, IPRL, RAD, RPL), anch 33-128 on ID validation -> OOD, head seeds 42-44\n\n| row | seeds done | ID (per seed) | OOD (per seed) | job (queue state) | state |\n|---|---|---|---|---|---|")
O = f"{D}/ood/runs"; j3 = ", ".join(st(f"d16_t3_s{s}") for s in S3)
for rep in ("full", "l2"):
    for k in ("l2", "qrl", "crl", "t2g", "hilp", "podsig", "podreg"):
        ss = [42] if k == "l2" else S3; a = [jv(O, rep, k, s, "anch_long") for s in ss]; b = [jv(O, rep, k, s, "anch_long", "ood") for s in ss]; done = [s for s, v in zip(ss, a) if v is not None]
        f = lambda v: " / ".join("pending" if x is None else f"{x:.3f}" for x in v)
        print(f"| {rep} / {'latent L2 (no training)' if k == 'l2' else k} | {','.join(map(str, done)) or '-'} | {f(a)} | {f(b)} | {j3 if k == 'l2' else 'as above'} | {'complete' if len(done) == len(ss) else 'PENDING' if not done else 'PARTIAL'} |")
