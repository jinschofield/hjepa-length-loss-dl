"""Dec 11: merge landscape_dec11_<env>.json into landscape_dec11.json; table env x model (mean ± sd over training seeds) + pre-registered rule."""
import json, os, numpy as np
D = "/scratch/js16012/tmp/bypass"; ENVS = ["fourroom", "cube", "pusht", "ant"]
MEAS = [("best_stop", -1), ("near_best", 1), ("spread", -1), ("drop5", 1), ("drop03", 1), ("cos_best", 1), ("cos_own", 1), ("first_closer", 1), ("fidelity", 1), ("fidelity_own", 1), ("grad_rel", 0), ("found_step", 0), ("arrive", 1)]
REG = ["best_stop", "near_best", "drop5", "cos_best", "fidelity"]
res = {"per_env": {}, "table": {}, "rule": {}}
for env in ENVS:
    f = f"{D}/landscape_dec11_{env}.json"
    if not os.path.exists(f): continue
    r = json.load(open(f)); res["per_env"][env] = {a: {k: v for k, v in x.items() if k != "per_pair"} for a, x in r.items()}
    for sub in ("all", "task", "val"):
        T = {}
        for kind in ("plain", "lenloss"):
            arms = {("_ts43" if a.endswith("_ts43") else "_ts44" if a.endswith("_ts44") else "_ts42"): x for a, x in r.items() if x["kind"] == kind and x.get("complete")}
            T[kind] = {m: {s: arms[s]["summary"][sub][m] for s in sorted(arms)} for m, _ in MEAS}
        res["table"].setdefault(env, {})[sub] = T
        if sub == "all":
            rule = {}
            for m, sgn in MEAS:
                p, l = T["plain"][m], T["lenloss"][m]; ss = [s for s in p if s in l and p[s] is not None and l[s] is not None]
                if not ss or sgn == 0: rule[m] = None; continue
                diff = [sgn * (l[s] - p[s]) for s in ss]; rule[m] = {"n_seeds": len(ss), "ll_better_all": bool(all(d > 0 for d in diff) and np.mean(diff) > 0), "mean_diff_signed": float(np.mean(diff))}
            res["rule"][env] = rule
fr = res["rule"].get("fourroom", {}); sup = [m for m in REG if fr.get(m) and fr[m]["ll_better_all"] and not any(res["rule"].get(e, {}).get(m, {}) and res["rule"][e][m]["ll_better_all"] for e in ("pusht", "ant"))]
res["verdict_measures_separating"] = sup; res["verdict"] = "SUPPORTED" if sup else "REFUTED"
json.dump(res, open(f"{D}/landscape_dec11.json", "w"), indent=1)
ms = lambda d: "NA" if not d or any(v is None for v in d.values()) else f"{np.mean(list(d.values())):.3f}±{np.std(list(d.values())):.3f}(n{len(d)})"
for env in res["table"]:
    print(f"== {env}")
    for m, _ in MEAS: print(f"  {m:13s} plain {ms(res['table'][env]['all']['plain'][m]):22s} LL {ms(res['table'][env]['all']['lenloss'][m]):22s} rule {res['rule'][env].get(m)}")
print("verdict", res["verdict"], sup)
