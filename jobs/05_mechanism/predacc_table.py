"""Merge predacc_dec11_<env>.json into predacc_dec11.json and print the table (torch-free)."""
import json, os, numpy as np
D = "/scratch/js16012/tmp/bypass"; out = {"per_env": {}, "summary": {}}
for env in ("fourroom", "cube", "pusht", "ant"):
    p = f"{D}/predacc_dec11_{env}.json"
    if not os.path.exists(p): continue
    r = json.load(open(p)); out["per_env"][env] = r; out["summary"][env] = {}
    for m in ("plain", "lenloss"):
        rs = [r[k] for k in r if k.startswith(m + "/")]; S = {}
        for key in ("L1", "L2", "L3", "L4", "chain22"):
            v = [x[key] for x in rs if x.get(key)]
            if not v: S[key] = None; continue
            med = np.array([x["median"] for x in v]); q5 = np.array([x["quintile_median"][4] for x in v]); q1 = np.array([x["quintile_median"][0] for x in v])
            S[key] = {"median_mean": med.mean(), "median_sd": med.std(ddof=1) if len(v) > 1 else 0.0, "q5_mean": q5.mean(), "q5_sd": q5.std(ddof=1) if len(v) > 1 else 0.0,
                      "q1_mean": q1.mean(), "n_seeds": len(v), "out_of_training": bool(v[0].get("out_of_training", False)), "per_seed_median": med.tolist(), "per_seed_q5": q5.tolist()}
        out["summary"][env][m] = S
    for key in ("L2", "L3", "chain22"):                                                    # paired LL vs plain per seed
        a, b = out["summary"][env]["plain"].get(key), out["summary"][env]["lenloss"].get(key)
        if a and b and a["n_seeds"] == b["n_seeds"]:
            for st in ("median", "q5"):
                pa, pb = np.array(a[f"per_seed_{st}"]), np.array(b[f"per_seed_{st}"])
                out["summary"][env].setdefault("paired", {})[f"{key}_{st}"] = {"ll_lower_seeds": int((pb < 0.9 * pa).sum()), "ratio_ll_over_plain": float(pb.mean() / pa.mean())}
json.dump(out, open(f"{D}/predacc_dec11.json", "w"), indent=1, default=float)
for env, s in out["summary"].items():
    for m in ("plain", "lenloss"):
        row = []
        for key in ("L1", "L2", "L3", "L4", "chain22"):
            x = s[m][key]; row.append("NA" if not x else f"{x['median_mean']:.3f}±{x['median_sd']:.3f}{'*' if x['out_of_training'] else ''} [q5 {x['q5_mean']:.3f}]")
        print(f"{env:8s} {m:7s} " + " | ".join(row))
    print("  paired", s.get("paired"))
