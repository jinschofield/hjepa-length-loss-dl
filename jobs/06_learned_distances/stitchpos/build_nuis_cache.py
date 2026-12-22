"""Dec 17 (T1): level-2 cache with nuisance dimensions appended. z' = [z, n], n has per-dimension std = mean per-dimension std of the
TRAINING latent.  gauss: one fixed i.i.d. N(0, sd^2) draw per recorded state.  walk: per episode a stationary AR(1), rho 0.95 per level-1
step, independent across episodes and dimensions.  Train seed 7, validation seed 8.  Same file format as build_cache.py.
  python build_nuis_cache.py <kind> <total_dim> [max_episodes]"""
import json, os, sys, numpy as np, torch
H = "/scratch/js16012/hjepa_home/l3cache"; kind, tot = sys.argv[1], int(sys.argv[2]); mx = int(sys.argv[3]) if len(sys.argv) > 3 else 0
tr = torch.load(f"{H}/dist_ant_s42_l2z_train.pt", map_location="cpu", weights_only=False); sd = float(tr["z"][:400000].float().std(0).mean()); RHO = 0.95
for sp, seed in (("train", 7), ("val", 8)):
    d = tr if sp == "train" else torch.load(f"{H}/dist_ant_s42_l2z_val.pt", map_location="cpu", weights_only=False)
    T = np.asarray(d["T"]); E = len(T) if not (mx and sp == "train") else mx; assert (T == T[0]).all(); L = int(T[0]); N = E * L; ex = tot - d["D"]; g = torch.Generator().manual_seed(seed)
    n = torch.empty(E, L, ex, dtype=torch.float16)
    for c in range(0, E, 1000):                                                                       # chunked to bound memory
        e = torch.randn(min(1000, E - c), L, ex, generator=g)
        if kind == "walk":
            for t in range(1, L): e[:, t] = RHO * e[:, t - 1] + (1 - RHO ** 2) ** 0.5 * e[:, t]
        n[c : c + e.shape[0]] = (sd * e).half()
    out = {"eps": np.asarray(d["eps"])[:E], "T": T[:E], "offsets": np.asarray(d["offsets"])[: E + 1], "z": torch.cat([d["z"][:N], n.reshape(N, ex)], 1), "D": tot, "enc_hash": d["enc_hash"], "model": d["model"], "l1_cache": d["l1_cache"],
           "nuis": {"kind": kind, "extra": ex, "sd": sd, "rho": RHO, "seed": seed}}
    p = f"{H}/dist_ant_s42_l2z_{kind}{tot}{'_smoke' if mx else ''}_{sp}.pt"; torch.save(out, p + ".tmp"); os.replace(p + ".tmp", p); json.dump(out["nuis"], open(p + ".nuis.json", "w"))
    print(f"NUIS saved {p} z {tuple(out['z'].shape)} sd {sd:.4f} nuis std {float(n[:50].float().std()):.4f} lag1 corr {float(torch.corrcoef(torch.stack([n[:200, :-1].float().flatten(), n[:200, 1:].float().flatten()]))[0, 1]):.3f}", flush=True)
