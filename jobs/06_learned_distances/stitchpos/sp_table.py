"""Dec 16: stitched-positives results table beside podreg / QRL / plain, head diagnostics, neighbour quality. Light (yaml/json only)."""
import json, os, re, glob
H = "/scratch/js16012/hjepa_home"; R = H + "/results"; D = "/scratch/js16012/tmp/bypass/stitchpos"
REF = {"ant": {"plain": 42.0, "podreg": 74.7, "QRL(Bursting)": 82.7, "QRL(Torch)": 85.3}, "antd5": {"plain": 8.7, "podreg": 26.7, "QRL(Bursting)": 68.7}}
CELLS = {"ant": ("l2o_fixed2_fd2", "ant_l2_seg"), "antd5": ("l2o_fixed2_fd2", "ant_l2_seg_d5")}; THR = {"ant": 77.7, "antd5": 58.7}


def sr(path):
    try:
        for l in open(path):
            m = re.match(r"success_rate:\s*([0-9.eE+-]+)", l)
            if m: v = float(m.group(1)); return v * 100 if v <= 1 else v
    except FileNotFoundError: return None


variants = sorted(os.path.basename(os.path.dirname(p)) for p in glob.glob(f"{H}/distheads/ant/s42/*/head.pt") if os.path.basename(os.path.dirname(p)).startswith(("sp_", "podexp")))
out = {"results": {}, "diag": {}, "pass": {}}
for c, (twin, tag) in CELLS.items():
    print(f"-- {c} | refs {REF[c]} | threshold {THR[c]}")
    for v in variants:
        rs = [sr(f"{R}/{twin}/{tag}_dc_{v}/p{s}/metrics.yaml") for s in (42, 43, 44)]; done = [r for r in rs if r is not None]
        if not done: continue
        m = sum(done) / len(done); out["results"][f"{c}:{v}"] = dict(per_seed=rs, mean=round(m, 1), n_seeds=len(done), meets=bool(m >= THR[c] and len(done) == 3))
        print(f"{c:6s} {v:18s} {'/'.join('-' if r is None else f'{r:.0f}' for r in rs)} = {m:.1f} | {'MEETS' if m >= THR[c] else 'no'}{'' if len(done) == 3 else ' (INCOMPLETE)'}")
for v in variants:
    a, b = out["results"].get(f"ant:{v}"), out["results"].get(f"antd5:{v}")
    if a and b: out["pass"][v] = bool(a["meets"] and b["meets"]); print(f"PASS RULE {v}: {'PASS' if out['pass'][v] else 'FAIL'} (normal {a['mean']}, far {b['mean']})")
for v in ["podreg", "qrl"] + variants:
    p = f"{H}/distheads/ant/s42/{v}/head.pt.json"
    if not os.path.exists(p): continue
    j = json.load(open(p)); val = j["val"]
    out["diag"][v] = dict(spearman_head=round(val["spearman_head_vs_steps"], 3), spearman_latent=round(val["spearman_latent_vs_steps"], 3), flat_N8=round(val.get("flat_N8", {}).get("head_cost_share_one_step_before", float("nan")), 3),
                          d_by_k={k: round(x, 2) for k, x in val["head_dist_by_steps"].items()}, steps=j["steps_done"], train_min=round(j["train_seconds"] / 60, 1), gpu=j["gpu"], stitch=(j.get("stitch") or {}).get("n_pairs"))
    print(f"DIAG {v:18s}", json.dumps(out["diag"][v]))
if os.path.exists(f"{D}/cross.json"):
    cr = json.load(open(f"{D}/cross.json")); out["cross"] = cr; print("CROSS-EPISODE (validation, truth = maze geodesic) bins", cr["geo_bins"], "n", cr["n_by_bin"])
    for k, v in cr.items():
        if isinstance(v, dict): print(f"CROSS {k:18s} spearman {v['spearman_geo']:.3f} | far-only(>=8) {v['spearman_far_only_ge8']:.3f} | AUC near/far {v['auc_near2_far8']:.3f} | d by bin {[round(x, 1) if x is not None else None for x in v['d_by_geo_bin']]}")
for p in sorted(glob.glob(f"{H}/distheads/ant/s42/stitch_pairs/pairs_*.pt.json")):
    j = json.load(open(p)); st = j["stats"]; print(f"NEIGHBOURS {j['space']}: thr {j['thr']}")
    for k in ("within_1macro", "random_cross", "nn1_all_anchors", "own_rule_q10", "own_rule_q50", "own_rule_q90", "q10", "q50", "q90"):
        if k in st: s = st[k]; print(f"   {k:16s} n {s.get('n')} | xy median {s.get('xy_median', float('nan')):.3f} mean {s.get('xy_mean', float('nan')):.3f} p90 {s.get('xy_p90', float('nan')):.3f} | share xy<=1 {s.get('share_xy_le1', float('nan')):.4f} xy>4 {s.get('share_xy_gt4', float('nan')):.4f} | geodesic>4 {s.get('share_geo_gt4', float('nan')):.4f} | anchors {s.get('share_anchors')}")
    out.setdefault("neigh", {})[j["space"]] = {"thr": j["thr"], "stats": st}
json.dump(out, open(f"{D}/stitchpos_dec16.json", "w"), indent=1)
