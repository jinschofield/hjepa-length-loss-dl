"""Dec 17: DROID planner-cost table for the FULL model (both = droid_l2o_fact_uni_resid_idm, training seeds 42/43/44) with heads trained on that
model's own level-2 latents. End distance, mean over planner seeds 1-3 x 16 clips (lower is better). No head = the DROID agent's results (droid_l2).
  python3 droid_table.py   -> prints a markdown table and writes droid_planner_table.md"""
import csv, json, os, statistics as st
H = "/scratch/js16012/hjepa_home"; B = "droid_l2o_fact_uni_resid_idm"; SFX = {42: "", 43: "_ts43", 44: "_ts44"}
ROWS = [("both, no head (DROID agent)", "droid_l2"), ("both + stitched (sp_exp)", "droid_l2_dcsp_sp"), ("both + podexp (no stitching)", "droid_l2_dcsp_podexp"),
        ("both + QRL", "droid_l2_dcsp_qrl"), ("both + podreg", "droid_l2_dcsp_podreg")]
def cell(ts, tag):
    v = []
    for p in (1, 2, 3):
        f = f"{H}/results/droid/{B}{SFX[ts]}_fd3/{tag}/p{p}/eval.csv"
        if os.path.exists(f):
            r = list(csv.reader(open(f))); v.append(float(r[1][0]))
    return st.mean(v) if len(v) == 3 else None
out = ["| planner (FULL model) | seed 42 | seed 43 | seed 44 | mean | seeds |", "|---|---|---|---|---|---|"]; res = {}
for name, tag in ROWS:
    c = [cell(ts, tag) for ts in (42, 43, 44)]; ok = [x for x in c if x is not None]; res[name] = c
    out.append(f"| {name} | " + " | ".join("-" if x is None else f"{x:.3f}" for x in c) + f" | {st.mean(ok):.3f} | {len(ok)} |" if ok else f"| {name} | - | - | - | - | 0 |")
base = res[ROWS[0][0]]
out.append(""); out.append("Paired difference to 'both, no head' per training seed (negative = head helps):")
for name, _ in ROWS[1:]:
    d = [a - b for a, b in zip(res[name], base) if a is not None and b is not None]
    if d: out.append(f"- {name}: " + ", ".join(f"{x:+.3f}" for x in d) + f" | mean {st.mean(d):+.3f} ({len(d)} seeds)")
out.append(""); out.append("Reference (DROID agent, t4_table.md, plain model): plain 2.988, both 2.884, plain + podreg 2.893, plain + qrl 2.987. Seed-to-seed 95% half-width there: 0.24-0.46.")
open("droid_planner_table.md", "w").write("\n".join(out) + "\n"); print("\n".join(out))
