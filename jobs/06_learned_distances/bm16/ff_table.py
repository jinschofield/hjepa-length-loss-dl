#!/usr/bin/env python3
"""Dec 17: FourRoom far (3 doors) follow-up table -> fr_far_followup.md (run: python3 ff_table.py)."""
from paired import *
F = "fourroom_l2o_fact_uni_resid"; Pm = "fourroom_l2o_fixed2"
C = {"both, no head": T + F + "_fd2/cpu_c3", "both + QRL added (w 1, pow 2)": T + F + "_fd2/far_c3_dc_qrl", "both + T2G replace (pow 1)": T + F + "_fd2/far_c3_dc_t2g",
     "A1 both + QRL replace, pow 1": T + F + "_fd2/far_c3_dc_qrl_rp1", "A2 both + QRL replace, pow 2": T + F + "_fd2/far_c3_dc_qrl_rp2",
     "plain, no head": T + Pm + "_fd2/cpu_c3", "plain + QRL added (Bursting)": B + Pm + "_fd2/far_c3_dc_qrl", "plain + T2G replace": T + Pm + "_fd2/far_c3_dc_t2g",
     "A3 plain + QRL replace, pow 1": T + Pm + "_fd2/far_c3_dc_qrl_rp1"}
for ts in (43, 44):
    C[f"ts{ts} both, no head"] = (T if ts == 43 else B) + f"{F}_ts{ts}_fd2/far_c3"; C[f"ts{ts} both + T2G replace"] = T + f"{F}_ts{ts}_fd2/far_c3_dc_t2g"
    C[f"ts{ts} plain, no head"] = B + f"{Pm}_ts{ts}_fd2/far_c3"; C[f"ts{ts} plain + T2G replace"] = T + f"{Pm}_ts{ts}_fd2/far_c3_dc_t2g"
L = {k: load(v) for k, v in C.items()}
o = ["# FourRoom far (3 doors) follow-ups (Dec 17 2026)", "", "Pre-registration: /scratch/js16012/tmp/bypass/t2g_both_prediction_dec13.md (Dec 17 block). 50 tasks, planner seeds 42/43/44, success %. Paired bootstrap over tasks (10,000 resamples), difference in points with a 95% interval; * = interval excludes 0.", "",
     "## Cells", "", "| cell | mean (planner 42/43/44) | path |", "|---|---|---|"]
o += [f"| {k} | {fmt(L[k])} | `{C[k]}` |" for k in C]
o += ["", "## Paired comparisons", "", "| comparison | difference |", "|---|---|"]
for a, b in [("A1 both + QRL replace, pow 1", "both + QRL added (w 1, pow 2)"), ("both + T2G replace (pow 1)", "A1 both + QRL replace, pow 1"), ("A2 both + QRL replace, pow 2", "A1 both + QRL replace, pow 1"),
             ("A2 both + QRL replace, pow 2", "both + QRL added (w 1, pow 2)"), ("A1 both + QRL replace, pow 1", "both, no head"), ("A3 plain + QRL replace, pow 1", "plain + QRL added (Bursting)"),
             ("A3 plain + QRL replace, pow 1", "plain + T2G replace"), ("A1 both + QRL replace, pow 1", "A3 plain + QRL replace, pow 1"),
             ("ts43 both + T2G replace", "ts43 plain + T2G replace"), ("ts44 both + T2G replace", "ts44 plain + T2G replace"), ("ts43 both + T2G replace", "ts43 both, no head"), ("ts44 both + T2G replace", "ts44 both, no head")]:
    o.append(f"| ({a}) - ({b}) | {paired(L[a], L[b])} |")
open("/scratch/js16012/tmp/bypass/bm16/fr_far_followup.md", "w").write("\n".join(o) + "\n"); print("\n".join(o))
