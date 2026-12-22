"""Dec 16 (droid16): ranking tables at three head seeds with the registered rule (JSON only; safe on the login node).
  python rank_table.py main   -> Task 2 (runs/main, validation 64 episodes)
  python rank_table.py ood    -> Task 3 (droid16/ood/runs: ID validation vs held-out labs)
Rule: A beats B when mean(A) - mean(B) >= 0.03 AND min over seeds of A > max over seeds of B."""
import glob, json, sys
import numpy as np
MODE = sys.argv[1]; SEEDS = [42, 43, 44]; BASE = ["qrl", "crl", "t2g", "hilp"]; KINDS = ["l2", "qrl", "crl", "t2g", "hilp", "podsig", "podreg"]
METS = [("anch_long", "anch 33-128"), ("anch_all", "anch all"), ("cross_auc_long", "xAUC long")]
ROOT = "/scratch/js16012/baselines/distance_droid/runs/main" if MODE == "main" else "/scratch/js16012/tmp/bypass/droid16/ood/runs"
REPS = ["pca16", "pca64", "full", "hist4", "nuis1536", "l2"] if MODE == "main" else ["full", "l2"]
R = {}
for f in glob.glob(f"{ROOT}/*/*_s*.json"):
    m = json.load(open(f)); R[(m["rep"], m["kind"], m["seed"])] = m


def vals(rep, k, key, split="val"):
    out = []
    for s in SEEDS:
        m = R.get((rep, k, s)) or (R.get((rep, k, 42)) if k == "l2" else None)          # latent L2: no training, one number
        if m is None: out.append(np.nan); continue
        out.append((m["val"] if split == "val" else m["val_extra"][split]).get(key, np.nan))
    return np.array(out, float)


def beats(a, b):
    return bool(np.all(np.isfinite(a)) and np.all(np.isfinite(b)) and a.mean() - b.mean() >= 0.03 and a.min() > b.max())


def verdict(a, b):
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))): return "PENDING (seed missing)"
    return "podreg" if beats(a, b) else "baseline" if beats(b, a) else "tie"


def table(rep, key, name, split="val", label=""):
    print(f"#### {rep}, {name}{label}\n\n| head | s42 | s43 | s44 | mean | SD | podreg vs head |\n|---|---|---|---|---|---|---|")
    pr = vals(rep, "podreg", key, split)
    for k in KINDS:
        v = vals(rep, k, key, split)
        if np.all(np.isnan(v)): continue
        sd = "-" if k == "l2" else f"{np.nanstd(v, ddof=1):.3f}"
        if np.any(np.isnan(v)): sd = "PENDING"
        print(f"| {k} | " + " | ".join("PENDING" if np.isnan(x) else f"{x:.3f}" for x in v) + f" | {np.nanmean(v):.3f}{' (partial)' if np.any(np.isnan(v)) else ''} | {sd} | {'' if k in ('podreg', 'l2', 'podsig') else verdict(pr, v)} |")
    print()


if MODE == "main":
    for rep in REPS:
        print(f"### view {rep}\n")
        for key, name in METS: table(rep, key, name)
    print("### Verdict summary (podreg vs each baseline; rule above)\n\n| view | metric | " + " | ".join(BASE) + " | best mean |\n|---|---|" + "---|" * (len(BASE) + 1))
    for rep in REPS:
        for key, name in METS:
            pr = vals(rep, "podreg", key); best = max(KINDS[1:], key=lambda k: np.nanmean(vals(rep, k, key)) if not np.all(np.isnan(vals(rep, k, key))) else -9)
            print(f"| {rep} | {name} | " + " | ".join(verdict(pr, vals(rep, k, key)) for k in BASE) + f" | {best} |")
    print("\n### Seed SD of anch 33-128 (P2d: below 0.03)\n\n| head | " + " | ".join(REPS) + " |\n|---|" + "---|" * len(REPS))
    for k in KINDS[1:]: print(f"| {k} | " + " | ".join("PENDING" if np.any(np.isnan(vals(r, k, 'anch_long'))) else f"{np.std(vals(r, k, 'anch_long'), ddof=1):.3f}" for r in REPS) + " |")
    miss = [f"{r} {k} s{s}" for r in REPS for k in KINDS[1:] for s in SEEDS if (r, k, s) not in R]
    print("\nMissing units (PENDING): " + (", ".join(miss) if miss else "none"))
else:
    for rep in REPS:
        print(f"### view {rep}\n")
        for key, name in METS:
            table(rep, key, name, "val", " — ID validation (200 episodes, training labs)"); table(rep, key, name, "ood", " — OOD (200 episodes, held-out labs)")
            ref = vals(rep, "l2", key, "ood") - vals(rep, "l2", key, "val")
            print(f"#### {rep}, {name}: gap = OOD - ID (per seed), excess = gap - latent-L2 gap ({ref[0]:+.3f})\n\n| head | s42 | s43 | s44 | mean gap | excess gap | old-64 ID (44 ep) | old-64 OOD (20 ep) |\n|---|---|---|---|---|---|---|---|")
            for k in KINDS:
                g = vals(rep, k, key, "ood") - vals(rep, k, key, "val")
                if np.all(np.isnan(g)): continue
                print(f"| {k} | " + " | ".join(f"{x:+.3f}" for x in g) + f" | {np.nanmean(g):+.3f} | {np.nanmean(g) - ref[0]:+.3f} | {np.nanmean(vals(rep, k, key, 'v64id')):.3f} | {np.nanmean(vals(rep, k, key, 'v64ood')):.3f} |")
            print()
    print("### Verdict summary on OOD (podreg vs each baseline)\n\n| view | metric | " + " | ".join(BASE) + " | podreg excess gap | most positive baseline excess gap |\n|---|---|" + "---|" * (len(BASE) + 2))
    for rep in REPS:
        for key, name in METS:
            ref = (vals(rep, "l2", key, "ood") - vals(rep, "l2", key, "val"))[0]; ex = lambda k: float(np.nanmean(vals(rep, k, key, "ood") - vals(rep, k, key, "val")) - ref)
            pr = vals(rep, "podreg", key, "ood")
            print(f"| {rep} | {name} | " + " | ".join(verdict(pr, vals(rep, k, key, 'ood')) for k in BASE) + f" | {ex('podreg'):+.3f} | {max(ex(k) for k in BASE):+.3f} |")
