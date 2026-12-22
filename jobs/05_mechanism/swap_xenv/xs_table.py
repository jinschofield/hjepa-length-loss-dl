"""Dec 10 cross-model stored-set swap: task success (training seed 42, planner seed 42, 50 tasks) per environment, paired over tasks.
Rows: unchanged plain, unchanged length loss, xin = length-loss model with plain's stored set (necessity), xout = plain model with the length-loss
stored set (sufficiency).  Differences are paired over the tasks both runs finished; 95% CI = percentile bootstrap over tasks (10000 draws, seed 0),
plus discordant task counts (b = only the first solves, c = only the second).  No torch.  usage: /scratch/js16012/envs/ts/bin/python xs_table.py [--smoke]   (numpy only; light, fine on the login node)"""
import glob, json, os, sys, numpy as np
H = "/scratch/js16012/hjepa_home/results"; SMK = "smk_" if "--smoke" in sys.argv else ""
ENVS = {"ant": ("l2o_fixed2", "l2o_rand_uni", "ant_l2_seg", "GPU"), "cube": ("cube_l2o_fixed2", "cube_l2o_rand_uni", "wp", "CPU"),
        "pusht": ("pusht_l2o_fixed2", "pusht_l2o_rand_uni", "wp", "CPU"), "fourroom": ("fourroom_l2o_fixed2", "fourroom_l2o_rand_uni", "wp", "CPU")}
def tasks(arm, tag):
    out = {}
    for f in glob.glob(f"{H}/{arm}_fd2/{tag}/p42/chunks/tasks_*.json"):
        s = int(os.path.basename(f)[6:9]); out.update({s + i: bool(x) for i, x in enumerate(json.load(open(f))["episode_successes"])})
    return out
def pct(d): return (100.0 * sum(d.values()) / len(d), len(d)) if d else (None, 0)
def diff(a, b, rng=np.random.default_rng(0)):                       # b - a, paired over common tasks
    k = sorted(set(a) & set(b))
    if not k: return None
    x = np.array([b[t] for t in k], float) - np.array([a[t] for t in k], float); bs = x[rng.integers(0, len(x), (10000, len(x)))].mean(1)
    return dict(n=len(k), d=100 * x.mean(), lo=100 * np.percentile(bs, 2.5), hi=100 * np.percentile(bs, 97.5), b=int((x < 0).sum()), c=int((x > 0).sum()))
fd = lambda r: "-" if r is None else "%+.1f [%+.1f, %+.1f] (n=%d; lost %d, gained %d)" % (r["d"], r["lo"], r["hi"], r["n"], r["b"], r["c"])
fs = lambda v: "-" if v[0] is None else "%.1f%s" % (v[0], "" if v[1] == 50 else " (%d/50 tasks)" % v[1])
res = {}
for env, (P, L, btag, dev) in ENVS.items():
    bp, bl = tasks(P, btag), tasks(L, btag); xi, xo = tasks(L, SMK + "xswap_in"), tasks(P, SMK + "xswap_out")
    g, dn, ds = diff(bp, bl), diff(bl, xi), diff(bp, xo)
    print(f"\n== {env}  (baselines: {btag}/p42, {dev}; plain = {P}, length loss = {L})")
    print("  unchanged plain        %s" % fs(pct(bp)))
    print("  unchanged length loss  %s   gain vs plain %s" % (fs(pct(bl)), fd(g)))
    print("  xin  (LL + plain set)  %s   vs unchanged LL    %s" % (fs(pct(xi)), fd(dn)))
    print("  xout (plain + LL set)  %s   vs unchanged plain %s" % (fs(pct(xo)), fd(ds)))
    if env == "fourroom":
        q2 = tasks(L, "q2"); print("  [ref] LL + own length-2 codes (q2, Dec 6)  %s   vs unchanged LL %s" % (fs(pct(q2)), fd(diff(bl, q2))))
    if g and g["d"] != 0:
        if dn: print("  share of the gain removed by xin:    %.2f" % (-dn["d"] / g["d"]))
        if ds: print("  share of the gain reproduced by xout: %.2f" % (ds["d"] / g["d"]))
    res[env] = dict(plain=pct(bp), lenloss=pct(bl), xin=pct(xi), xout=pct(xo), gain=g, xin_minus_ll=dn, xout_minus_plain=ds)
    ck = f"/scratch/js16012/tmp/bypass/swap_xenv/queues/{env}_xswap_check.json"
    if os.path.exists(ck): c = json.load(open(ck)); print("  map R2 plain->LL %s | LL->plain %s" % (c["r2_plain_to_lenloss"], c["r2_lenloss_to_plain"]))
json.dump(res, open(f"/scratch/js16012/tmp/bypass/swap_xenv/xs_table{'_smoke' if SMK else ''}.json", "w"), indent=1)
