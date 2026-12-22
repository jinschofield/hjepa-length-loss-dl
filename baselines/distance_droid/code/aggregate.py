"""Dec 13 (distance_droid): collect runs/<tree>/<rep>/<kind>_s<seed>.json into tables (mean over seeds, and +- sd across seeds when >1).
  python aggregate.py [runs/main] > table.md     (JSON only; safe on the login node)"""
import glob, json, os, sys
import numpy as np

ROOT = sys.argv[1] if len(sys.argv) > 1 else "/scratch/js16012/baselines/distance_droid/runs/main"
REPS = ["pca16", "pca64", "full", "hist4", "nuis1536", "l2"]; KINDS = ["l2", "qrl", "crl", "t2g", "podreg", "podsig", "hilp"]
COLS = [("anch_short", "anch 1-8"), ("anch_medium", "anch 9-32"), ("anch_long", "anch 33-128"), ("anch_all", "anch all"), ("pair_long", "pair 33-128"),
        ("cross_auc_medium", "xAUC med"), ("cross_auc_long", "xAUC long"), ("d_rand_cv", "d CV"), ("emb_part_ratio", "emb PR"), ("d_k1_over_long", "d1/dlong")]
R = {}
for f in glob.glob(f"{ROOT}/*/*_s*.json"):
    m = json.load(open(f)); R.setdefault((m["rep"], m["kind"]), []).append(m)


def cell(ms, key):
    v = np.array([m["val"].get(key, np.nan) for m in ms], dtype=float)
    return f"{np.nanmean(v):.3f}" + (f"±{np.nanstd(v, ddof=1):.3f}" if len(v) > 1 else "")


print(f"Root {ROOT}. Validation episodes only. anch = goal-anchored Spearman(d(s_t, g), g - t) by window (level-1 steps); pair = pooled pairs; "
      "xAUC = P(d(other-episode state, g) > d(same-episode state at that window, g)); d CV = CV of d on random val pairs; emb PR = participation ratio.\n")
for rep in REPS:
    rows = [(k, R[(rep, k)]) for k in KINDS if (rep, k) in R]
    if not rows: continue
    din = rows[0][1][0]["din"]; extra = f", PCA var share {rows[0][1][0]['pca_var_share']:.2f}" if "pca_var_share" in rows[0][1][0] else ""
    print(f"### {rep} (input dim {din}{extra})\n")
    print("| head | n seeds | steps | " + " | ".join(c[1] for c in COLS) + " |"); print("|---" * (len(COLS) + 3) + "|")
    for k, ms in rows:
        st = ms[0].get("steps_done", "-")
        print(f"| {k} | {len(ms)} | {st} | " + " | ".join(cell(ms, c[0]) for c in COLS) + " |")
    print()
# compact dimension-axis view for the primary metric
for key, name in (("anch_long", "anch 33-128"), ("anch_all", "anch all"), ("cross_auc_long", "xAUC long")):
    print(f"### Dimension axis: {name}\n"); print("| head | " + " | ".join(REPS) + " |"); print("|---" * (len(REPS) + 1) + "|")
    for k in KINDS:
        if not any((r, k) in R for r in REPS): continue
        print(f"| {k} | " + " | ".join(cell(R[(r, k)], key) if (r, k) in R else "-" for r in REPS) + " |")
    print()
