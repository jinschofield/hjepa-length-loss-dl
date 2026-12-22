"""Dec 13 tdist results: success per planner seed (completed metrics, else partial chunks marked *), geometry, val logs."""
import json, glob, os, re
R = "/scratch/js16012/hjepa_home/results"; out = {}
def sr(d):
    m = os.path.join(d, "metrics.yaml")
    if os.path.exists(m):
        for l in open(m):
            if l.startswith("success_rate"): return float(l.split()[1]), 50, True
    s = []
    for f in sorted(glob.glob(d + "/chunks/*.json")): s += json.load(open(f))["episode_successes"]
    return (100 * sum(s) / len(s), len(s), False) if s else (None, 0, False)
rows = [("ant", a, c) for a in ["l2o_fixed2", "l2o_rand_uni", "l2o_fact_fixed2_resid", "l2o_fact_uni_resid"] for c in ["ant_l2_seg", "ant_l2_seg_d5"]] + \
       [("fourroom", "fourroom_" + a, c) for a in ["l2o_fixed2", "l2o_rand_uni", "l2o_fact_fixed2_resid", "l2o_fact_uni_resid"] for c in ["fourroom_l2_seg", "cpu_c3|gpu_c3"]]
for env, a, c in rows:
    for arm in (a, a + "_td1"):
        cc = c.split("|")[0 if arm == a else -1]
        vals = [sr(f"{R}/{arm}_fd2/{cc}/p{s}") for s in (42, 43, 44)]
        ok = [v for v in vals if v[0] is not None]; mean = sum(v[0] for v in ok) / len(ok) if ok else None
        txt = " ".join("-" if v[0] is None else f"{v[0]:.1f}{'' if v[2] else '*(%d)' % v[1]}" for v in vals)
        print(f"{env:9s} {cc:16s} {arm:38s} {txt:32s} mean {'' if mean is None else round(mean, 1)}"); out[f"{arm}/{cc}"] = {"per_seed": vals, "mean": mean}
print()
for env in ("ant", "fourroom"):
    fixed = {"ant": ["a0", "a6"], "fourroom": ["f0", "f5"]}[env]
    for f in sorted(set(glob.glob(f"{R}/diag/farplan_{env}_td*.json"))) + [f"{R}/diag/farplan_{env}_{t}.json" for t in fixed]:
        for arm, r in json.load(open(f)).items():
            g = r.get("geometry", {}); p = r.get("plan", {}).get("med", {})
            print(f"{env:9s} {arm:38s} to_goal_1..4 " + " ".join(f"{g.get(f'to_goal_{k}', float('nan')):.3f}" for k in (1, 2, 3, 4)) + f" | xy {g.get('xy_to_goal_1', float('nan')):.3f} | plan lat_left {p.get('lat_left', float('nan')):.3f} xy_left {p.get('xy_left', float('nan')):.3f} arrive {p.get('arrive', float('nan')):.2f}")
            out[f"geo/{arm}"] = {"geometry": g, "plan": p}
json.dump(out, open("/scratch/js16012/tmp/bypass/tdist/tdist_results_dec13.json", "w"), indent=1)
