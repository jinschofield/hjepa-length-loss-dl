"""Dec 16 (droid16, Task 4): end distance of the plain planner with a learned-distance head in the level-2 cost, against plain / length / residual / both.
Pre-registration: droid_strengthen_prediction_dec16.md. Run in a CPU job (imports torch for the per-clip recompute). Unit = training seed."""
import csv, json, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, "/scratch/js16012/H-JEPA_official/h_jepa")
from droid_eval import clip_metrics
R = Path("/scratch/js16012/hjepa_home/results/droid"); PLAIN = "droid_l2o_fixed3_idm"
ARMS = {"plain": (PLAIN, "droid_l2"), "length": ("droid_l2o_rand_uni_idm", "droid_l2"), "residual": ("droid_l2o_fact_fixed3_resid_idm", "droid_l2"), "both (ours)": ("droid_l2o_fact_uni_resid_idm", "droid_l2")}
HEADS = ["qrl", "crl", "t2g", "podreg", "hilp"]
for k in HEADS: ARMS[f"plain + {k}"] = (PLAIN, f"droid_l2_dc_{k}")
ARMS["plain + t2g (native: head only, pow 1)"] = (PLAIN, "droid_l2_dc_t2g_p1o1")
SEEDS = [42, 43, 44]; PS = [1, 2, 3]; T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 47: 2.012}
sfx = lambda s: "" if s == 42 else f"_ts{s}"


def per_clip(d):
    paths = sorted(d.glob("ep_*/actions.pt"), key=lambda q: int(q.parent.name[3:]))
    if len(paths) != 16 or not (d / "eval.csv").exists(): return None
    v = np.array([clip_metrics(**torch.load(q))["ate/end_distance"] for q in paths]); ref = float(list(csv.reader(open(d / "eval.csv")))[1][0])
    assert abs(v.mean() - ref) < 1e-6, (d, v.mean(), ref); return v


def parts(d):
    r = list(csv.DictReader(open(d / "eval.csv")))[0]; return [float(r[f"ate/end_distance{x}"]) for x in ("_xyz", "_orientation", "_closure")]


def ci(x):
    x = np.asarray(x, float); n = len(x)
    return (float(x.mean()), float("nan")) if n < 2 else (float(x.mean()), float(T975.get(n - 1, 1.96) * x.std(ddof=1) / np.sqrt(n)))


clips, prt = {}, {}
for a, (m, sub) in ARMS.items():
    for s in SEEDS:
        ds = [R / f"{m}{sfx(s)}_fd3" / sub / f"p{p}" for p in PS]; v = [per_clip(d) for d in ds]
        if all(x is not None for x in v): clips[(a, s)] = np.stack(v); prt[(a, s)] = np.mean([parts(d) for d in ds], 0)
sm = {k: float(v.mean()) for k, v in clips.items()}
print("end distance, mean over planner seeds 1-3 x 16 clips (lower is better); training seeds 42-44\n")
print("| planner | seed 42 | seed 43 | seed 44 | mean | 95% half-width (n) | xyz | orientation | closure |\n|---|---|---|---|---|---|---|---|---|")
for a in ARMS:
    xs = [sm.get((a, s)) for s in SEEDS]; got = [x for x in xs if x is not None]
    if not got: continue
    m, h = ci(got); pp = np.mean([prt[(a, s)] for s in SEEDS if (a, s) in prt], 0)
    print(f"| {a} | " + " | ".join(f"{x:.3f}" if x is not None else "NA" for x in xs) + f" | {m:.3f} | {h:.3f} ({len(got)}) | " + " | ".join(f"{x:.3f}" for x in pp) + " |")
print("\nper planner seed (p1 / p2 / p3):")
for (a, s), v in clips.items(): print(f"  {a:42s} seed {s}: " + " / ".join(f"{x:.3f}" for x in v.mean(1)))


def contrast(a, b):
    """a - b, paired over training seeds; clip-level over the 48 cells of the common seeds."""
    com = [s for s in SEEDS if (a, s) in sm and (b, s) in sm]
    if not com: return
    d = [sm[(a, s)] - sm[(b, s)] for s in com]; m, h = ci(d); lo, hi = m - h, m + h
    v = "no interval (one training seed): descriptive only" if len(d) < 2 else ("first is better" if hi < 0 and m <= -0.10 else "first is worse" if lo > 0 and m >= 0.10 else "no difference established")
    dc = np.mean([clips[(a, s)] for s in com], 0) - np.mean([clips[(b, s)] for s in com], 0); cm, ch = ci(dc.ravel())
    print(f"| {a} - {b} | {m:+.3f} | [{lo:+.3f}, {hi:+.3f}] | {len(d)} | {np.round(d, 3).tolist()} | {v} | {cm:+.3f} +- {ch:.3f}, first wins {float((dc < 0).mean()):.0%} |")


H = "| contrast (first - second) | mean | 95% paired t | n seeds | per seed | verdict (registered rule) | clip level (48 cells) |\n|---|---|---|---|---|---|---|"
X = [a for a in ARMS if a.startswith("plain + ")]
print("\nDoes the head help the plain planner?\n\n" + H); [contrast(a, "plain") for a in X]
print("\nOurs against the plain planner with a head\n\n" + H); [contrast("both (ours)", a) for a in ["plain"] + X]
print("\nLength loss and residual against the plain planner with a head\n\n" + H); [contrast(o, a) for o in ("length", "residual") for a in X[:5]]
print("\npodreg as the cost against the other heads as the cost\n\n" + H); [contrast("plain + podreg", f"plain + {k}") for k in ("qrl", "crl", "t2g", "hilp")]
json.dump({"per_seed": {f"{a}|{s}": v for (a, s), v in sm.items()}}, open("/scratch/js16012/tmp/bypass/droid16/t4_table.json", "w"), indent=1)
