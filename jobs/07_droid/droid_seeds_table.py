"""Dec 14 DROID 2x2 table (pre-registration: droid_seeds_prediction_dec14.md). Run in a CPU job (imports torch).
Per-clip ate/end_distance recomputed from ep_k/actions.pt with droid_eval.clip_metrics; checked against eval.csv."""
import csv, json, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, "/scratch/js16012/H-JEPA_official/h_jepa")
from droid_eval import clip_metrics

R = Path("/scratch/js16012/hjepa_home/results/droid")
ARMS = {"plain": "droid_l2o_fixed3_idm", "length": "droid_l2o_rand_uni_idm",
        "residual": "droid_l2o_fact_fixed3_resid_idm", "both": "droid_l2o_fact_uni_resid_idm"}
SEEDS = [42, 43, 44, 45, 46, 47]; PS = [1, 2, 3]
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 47: 2.012}
sfx = lambda s: "" if s == 42 else f"_ts{s}"

def run_dir(arm, s, p, sub="droid_l2"):
    return R / f"{ARMS[arm]}{sfx(s)}_fd3" / sub / f"p{p}"

def per_clip(d):
    paths = sorted(d.glob("ep_*/actions.pt"), key=lambda q: int(q.parent.name[3:]))
    if len(paths) != 16 or not (d / "eval.csv").exists():
        return None
    v = np.array([clip_metrics(**torch.load(q))["ate/end_distance"] for q in paths])
    ref = float(list(csv.reader(open(d / "eval.csv")))[1][0])
    assert abs(v.mean() - ref) < 1e-6, (d, v.mean(), ref)
    return v

def ci(x):
    x = np.asarray(x, float); n = len(x)
    if n < 2: return float(x.mean()), float("nan")
    return float(x.mean()), float(T975.get(n - 1, 1.96) * x.std(ddof=1) / np.sqrt(n))

clips = {}  # (arm, seed) -> [3, 16]
for a in ARMS:
    for s in SEEDS:
        v = [per_clip(run_dir(a, s, p)) for p in PS]
        if all(x is not None for x in v): clips[(a, s)] = np.stack(v)
seedmean = {k: float(v.mean()) for k, v in clips.items()}
out = {"per_seed": {f"{a}|{s}": seedmean.get((a, s)) for a in ARMS for s in SEEDS},
       "per_seed_planner": {f"{a}|{s}": clips[(a, s)].mean(1).tolist() for (a, s) in clips}}

print("end distance, mean over planner seeds 1-3 x 16 clips (lower is better)")
print(f"{'arm':10s}" + "".join(f"{s:>8d}" for s in SEEDS) + "   mean +- 95% (n)")
arm_stats = {}
for a in ARMS:
    xs = [seedmean.get((a, s)) for s in SEEDS]
    got = [x for x in xs if x is not None]; m, h = ci(got) if got else (float("nan"), float("nan"))
    arm_stats[a] = (m, h, len(got))
    print(f"{a:10s}" + "".join(f"{x:8.3f}" if x is not None else f"{'NA':>8s}" for x in xs) + f"   {m:.3f} +- {h:.3f} ({len(got)})")
out["arm_means"] = arm_stats

def contrast(fn, name, need=tuple(ARMS)):
    d = []
    for s in SEEDS:
        if all((a, s) in seedmean for a in need): d.append(fn({a: seedmean[(a, s)] for a in need}))
    m, h = ci(d) if d else (float("nan"), float("nan"))
    lo, hi = m - h, m + h
    verdict = ("better" if hi < 0 and m <= -0.10 else "worse" if lo > 0 and m >= 0.10 else "no difference established")
    print(f"{name:34s} mean {m:+.3f}  95% [{lo:+.3f}, {hi:+.3f}]  n={len(d)}  per-seed {np.round(d, 3).tolist()}  -> {verdict}")
    return {"mean": m, "lo": lo, "hi": hi, "n": len(d), "per_seed": d, "verdict": verdict}

print("\npaired over training seeds (rule: CI below 0 and mean <= -0.10 = better)")
out["paired"] = {
    "length - plain": contrast(lambda x: x["length"] - x["plain"], "length - plain", ("length", "plain")),
    "residual - plain": contrast(lambda x: x["residual"] - x["plain"], "residual - plain", ("residual", "plain")),
    "both - plain": contrast(lambda x: x["both"] - x["plain"], "both - plain", ("both", "plain")),
    "length main effect": contrast(lambda x: (x["length"] + x["both"] - x["plain"] - x["residual"]) / 2, "length main effect"),
    "residual main effect": contrast(lambda x: (x["residual"] + x["both"] - x["plain"] - x["length"]) / 2, "residual main effect"),
    "interaction": contrast(lambda x: x["both"] - x["length"] - x["residual"] + x["plain"], "interaction (both-len-res+plain)"),
}
print("\nsecondary: clip-level (48 cells = 3 planner seeds x 16 clips, mean over common training seeds)")
out["clip_level"] = {}
for a in ["length", "residual", "both"]:
    common = [s for s in SEEDS if (a, s) in clips and ("plain", s) in clips]
    if not common: continue
    da = np.mean([clips[(a, s)] for s in common], 0) - np.mean([clips[("plain", s)] for s in common], 0)
    m, h = ci(da.ravel()); win = float((da < 0).mean())
    print(f"{a:10s} - plain  mean {m:+.3f} +- {h:.3f}  arm wins {win:.0%} of cells  (seeds {common})")
    out["clip_level"][a] = {"mean": m, "half": h, "win_frac": win, "seeds": common}

print("\nrecheck (current code vs stored eval.csv, seed 42)")
out["recheck"] = {}
for a in ["plain", "both"]:
    for p in PS:
        new, old = run_dir(a, 42, p, "droid_l2_recheck") / "eval.csv", run_dir(a, 42, p) / "eval.csv"
        if new.exists():
            n_, o_ = (float(list(csv.reader(open(f)))[1][0]) for f in (new, old))
            print(f"{a:8s} p{p}: stored {o_:.4f} recheck {n_:.4f} diff {n_ - o_:+.4f}"); out["recheck"][f"{a}|p{p}"] = [o_, n_]
json.dump(out, open("/scratch/js16012/tmp/bypass/droid_seeds_dec14.json", "w"), indent=1, default=float)
