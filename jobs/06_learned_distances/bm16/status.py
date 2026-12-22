#!/usr/bin/env python3
"""MATRIX_status.md: every bm16 cell with per-seed values, mean, job and state. Reads files and squeue only."""
import subprocess, re, datetime, os
D = "/scratch/js16012/tmp/bypass/bm16/"
ids = {}
for l in open(D + "jobs.txt"):
    p = l.split()
    if len(p) > 1 and p[0].startswith("bm16_") and p[1].isdigit(): ids[p[0]] = p[1]
q = dict(l.split() for l in subprocess.run("squeue -u js16012 -h -o '%i %T'", shell=True, capture_output=True, text=True).stdout.splitlines())
def job(title, env, row):
    r = row.lower().replace("plain + ", "plain_").replace("both + ", "both_").replace("in-model (td1)", "td1")
    if "FourRoom" in env: return ["bm16_fr_*"]
    if "5 cells" in env and "t2g" in r: return ["bm16_antd5_" + r]
    if "moved" in title: return ["bm16_both_qrl_" + {"AntMaze normal": "ant", "AntMaze far 5 cells": "antd5", "Push-T": "pusht"}[env]]
    if "long" in title: o = re.search(r"\((\d+)", env).group(1); return [f"bm16_scene_o{o}_{i}" for i in (1, 2, 3)]
    if "beyond" in title: c = "c6" if "6 cells" in env else "d7"; return [f"bm16_a67_{c}_" + {"length": "length", "residual": "resid"}.get(r, r)]
    if "td1" in r: return ["bm16_td1eval"]
    e = {"Push-T": "pusht", "Cube": "cube"}.get(env, "scene"); return ["bm16_hev_" + e] if "_" in r else []
out = [f"# bm16 matrix status ({datetime.datetime.now():%Y-%m-%d %H:%M}; regenerated at the end of each bm16 job)\n", "Values are success % over 50 tasks, training seed 42, planner seeds 42/43/44. T = /scratch/js16012/hjepa_home/results/. A bracket is successes/finished tasks of an unfinished planner seed.\n", "Dec 17 07:35: Scene 240-step goals are PAUSED at the floor (finished rows stay below). Held jobs cannot be released on Torch (requeue-held); Scene 240, the dimension-axis job and AntMaze 6/7 need cancel and resubmit when the author says so. Running: FourRoom far finish only (bm16_fr2_*).\n"]
title = ""
for l in subprocess.run(["python3", D + "fill_table.py"], capture_output=True, text=True).stdout.splitlines():
    if l.startswith("### "): title = l[4:]; out += ["", l, "", "| cell | method | per planner seed | mean | path | job | state |", "|---|---|---|---|---|---|---|"]; continue
    m = re.match(r"\| (.*?) \| (.*?) \| (.*) (`T/.*`) \|", l)
    if not m or m.group(1) == "environment": continue
    env, row, val, path = m.groups(); js = job(title, env, row)
    jl = ", ".join(f"{j} {ids.get(j, '')}".strip() for j in js) or "existing"
    if val.startswith("INCOMPLETE"):
        per, mean = val[11:], "-"; frs = [k for k, v in q.items() if v == "RUNNING"] if js == ["bm16_fr_*"] else []
        run = any(q.get(ids.get(j, "x")) == "RUNNING" for j in js)
        st = "running" if run else ("partial, queued" if "[0/0 tasks] [0/0 tasks] [0/0 tasks]" not in per else "pending")
        if js == ["bm16_fr_*"]: st = "FourRoom workers (see squeue bm16_fr_*); " + ("partial" if st != "pending" else "pending")
        if not js: st = "not run on Torch (Bursting result exists; see the matrix file)"
    else: mean, per = val.split(" ")[0], val.split(" ")[1].strip("()"); st = "done"
    if "240-step" in env and st != "done": st = "PAUSED at the floor (26887014 requeued+held on Dec 17 07:35, chain 26887015/26887016 behind it; not dropped, resumes by task chunk when slots are free)"
    if st != "done" and any(q.get(ids.get(j, "x")) == "PENDING" for j in js) and "PAUSED" not in st and "a67" in jl: st += "; HELD (AntMaze 6/7 on hold, or to resubmit on release)"
    out.append(f"| {env} | {row} | {per} | {mean} | {path} | {jl} | {st} |")
out += ["", "### FourRoom far (3 doors): rows that already exist as files on Torch (not bm16 jobs)", "", "| method | per planner seed | mean | path (p42, p43, p44 /metrics.yaml inside) | state |", "|---|---|---|---|---|",
    "| both, no head | 74/60/70 | 68.0 | /scratch/js16012/hjepa_home/results/fourroom_l2o_fact_uni_resid_fd2/cpu_c3 | done |",
    "| plain, no head | 2/2/0 | 1.3 | /scratch/js16012/hjepa_home/results/fourroom_l2o_fixed2_fd2/cpu_c3 | done |",
    "| plain + QRL | 48/42/46 | 45.3 | /scratch/js16012/burst_results/fourroom_l2o_fixed2_fd2/far_c3_dc_qrl | done (Bursting run, copied to Torch) |",
    "| plain + HILP | 48/42/46 | 45.3 | /scratch/js16012/burst_results/fourroom_l2o_fixed2_fd2/far_c3_dc_hilp | done (Bursting; same per-seed numbers as QRL, files differ) |",
    "| plain + CRL | 4/6/4 | 4.7 | /scratch/js16012/burst_results/fourroom_l2o_fixed2_fd2/far_c3_dc_crl | done (Bursting) |",
    "", "FourRoom far plain + T2G and both + T2G: finishing in jobs bm16_fr2_* (26929866-26929871), one planner seed per job, three lanes."]
for scr in ("ff_table.py", "rh_table.py"):
    if os.path.exists(D + scr):
        r = subprocess.run(["python3", D + scr], capture_output=True, text=True, cwd=D).stdout
        out += ["", "---", ""] + [("##" + l if l.startswith("#") else l) for l in r.splitlines()]
open(D + "MATRIX_status.md", "w").write("\n".join(out) + "\n")
