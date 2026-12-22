"""Dec 10: length-loss reachability test (prediction tmp/bypass/lenloss_reach_prediction_dec10.md). p_reached_q exactly as reach_q.py.
Per call also the waypoint step size sqrt(D * msq(w1 - o)) / step_true (step_true = median norm of a real length-2 level-2 step, lenmech json)."""
import glob, json, os, sys, numpy as np, torch
RES = "/scratch/js16012/hjepa_home/results"; LR = "/scratch/js16012/tmp/bypass/lenreach/runs"; HJ = "/scratch/js16012/tmp/bypass/hijack/runs"
LM = {"ant": "lenmech_ant_l.json", "cube": "lenmech_cube_lm.json", "pusht": "lenmech_pusht_lm.json", "fourroom": "lenmech_fourroom_l.json"}
def calls(files):
    r, s = [], []
    for f in files:
        wl = torch.load(f, weights_only=False)
        for a, b in zip(wl[:-1], wl[1:]):
            w1 = a.get("w1", a["wall"][1] if "wall" in a and len(a["wall"]) > 1 else None)
            if w1 is None: continue
            o, w1, o2 = a["o"].reshape(-1).float(), w1.reshape(-1).float(), b["o"].reshape(-1).float()
            pred = float(((w1 - o) ** 2).mean()); real = float(((o2 - w1) ** 2).mean()); r.append(real / max(pred, 1e-8)); s.append((pred * o.numel()) ** 0.5)
    return np.array(r), np.array(s)
def tasks_of(env, arm):
    """task index -> list of wplog files (one task each)"""
    full = arm if env == "ant" else f"{env}_{arm}"
    if env == "ant":
        root = f"{HJ}/{full}_fd2" if arm == "l2o_fixed2" else f"{LR}/{full}_fd2"
        return {int(d[-2:]): sorted(glob.glob(f"{d}/wplog/*.pt"))[-1:] for d in sorted(glob.glob(f"{root}/t*")) if glob.glob(f"{d}/wplog/*.pt")}
    fs = sorted(glob.glob(f"{RES}/{full}_fd2/wp/p42/wplog/tasks_*.pt"))
    return {int(os.path.basename(f)[6:9]): [f] for f in fs}
out = {}; rng = np.random.default_rng(0)
for env in sys.argv[1:]:
    lm = json.load(open(f"{RES}/diag/{LM[env]}")); E = {}
    for base in ("l2o_fixed2", "l2o_rand_uni"):
        for sd in ("", "_ts43", "_ts44"):
            arm = base + sd; key = arm if env == "ant" else f"{env}_{arm}"; st = lm[key]["step_true"]
            T = tasks_of(env, arm); per = {}
            for t, fs in T.items():
                r, s = calls(fs); per[t] = (r, s / st)
            E[(base, sd)] = per
    rep = {}
    for base in ("l2o_fixed2", "l2o_rand_uni"):
        R = np.concatenate([E[(base, sd)][t][0] for sd in ("", "_ts43", "_ts44") for t in E[(base, sd)]]); S = np.concatenate([E[(base, sd)][t][1] for sd in ("", "_ts43", "_ts44") for t in E[(base, sd)]])
        seeds = {sd or "_ts42": dict(tasks=len(E[(base, sd)]), calls=int(sum(len(v[0]) for v in E[(base, sd)].values())), p_reached_q=float(np.mean(np.concatenate([v[0] for v in E[(base, sd)].values()]) < 0.25)),
                 step=float(np.median(np.concatenate([v[1] for v in E[(base, sd)].values()])))) for sd in ("", "_ts43", "_ts44")}
        rep[base] = dict(calls=len(R), p_reached_q=float((R < 0.25).mean()), median_ratio=float(np.median(R)), step_median=float(np.median(S)), step_mean=float(S.mean()), seeds=seeds)
    # paired by (seed, task): per-task reached share; bootstrap over tasks, 3 seeds of a task together
    tasks = sorted(set.intersection(*[set(k for k, v in E[(b, sd)].items() if len(v[0])) for b in ("l2o_fixed2", "l2o_rand_uni") for sd in ("", "_ts43", "_ts44")]))
    D = np.array([[(E[("l2o_rand_uni", sd)][t][0] < 0.25).mean() - (E[("l2o_fixed2", sd)][t][0] < 0.25).mean() for sd in ("", "_ts43", "_ts44")] for t in tasks])
    DS = np.array([[np.median(E[("l2o_rand_uni", sd)][t][1]) - np.median(E[("l2o_fixed2", sd)][t][1]) for sd in ("", "_ts43", "_ts44")] for t in tasks])
    bs = lambda X: np.percentile(X.mean(1)[rng.integers(0, len(X), (10000, len(X)))].mean(1), [2.5, 97.5]).tolist()
    rep["paired_randuni_minus_fixed2"] = dict(tasks=len(tasks), diff=float(D.mean()), ci95=bs(D), per_seed=D.mean(0).tolist(), step_diff=float(DS.mean()), step_ci95=bs(DS))
    # size-matched: reached share in step-size bins (pooled quantile edges)
    allS = np.concatenate([rep_ for rep_ in [np.concatenate([E[(b, sd)][t][1] for sd in ("", "_ts43", "_ts44") for t in E[(b, sd)]]) for b in ("l2o_fixed2", "l2o_rand_uni")]])
    edges = np.quantile(allS, [0, .25, .5, .75, 1]); bins = {}
    for b in ("l2o_fixed2", "l2o_rand_uni"):
        R = np.concatenate([E[(b, sd)][t][0] for sd in ("", "_ts43", "_ts44") for t in E[(b, sd)]]); S = np.concatenate([E[(b, sd)][t][1] for sd in ("", "_ts43", "_ts44") for t in E[(b, sd)]])
        idx = np.clip(np.searchsorted(edges, S, side="right") - 1, 0, 3); bins[b] = [[float((R[idx == i] < 0.25).mean()) if (idx == i).any() else None, int((idx == i).sum())] for i in range(4)]
    rep["size_bins"] = dict(edges=edges.tolist(), **bins)
    out[env] = rep; print(env, json.dumps(rep, indent=1), flush=True)
p = "/scratch/js16012/tmp/bypass/lenreach/lenreach_result.json"; old = json.load(open(p)) if os.path.exists(p) else {}; old.update(out); json.dump(old, open(p, "w"), indent=1)
