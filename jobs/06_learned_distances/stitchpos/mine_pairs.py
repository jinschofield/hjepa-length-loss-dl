"""Dec 16: cross-episode near-neighbour pairs for stitched positives. TRAINING split only.

Spaces: l2 = frozen level-2 latent of the plain H-JEPA (the planner's state; the world model's latent), l1 = level-1 encoder output
(the level-2 encoder's input), pix = 16x16x3 average-pooled pixels (optional file), rand = random cross-episode partner.
Anchors: every level-1 step at even t (phase 0). Database: all states of OTHER episodes. Euclidean distance on raw features.
Thresholds: quantiles (--q) of the within-episode 1-macro-step distance ||x_t - x_{t+2}|| in the SAME space.
Output: top-KNN neighbours per anchor, thresholds, pair lists per threshold, neighbour quality vs true xy (logging only; xy is never
used to choose pairs)."""
import argparse, json, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sp_common as C


def feats(space, a):
    d = torch.load(a.cache, map_location="cpu", weights_only=False); eps, T, off = np.asarray(d["eps"]), np.asarray(d["T"]), np.asarray(d["offsets"])
    if a.max_episodes: eps, T, off = eps[: a.max_episodes], T[: a.max_episodes], off[: a.max_episodes + 1]
    N = int(off[-1])
    if space in ("l2", "rand"): X = d["z"][:N]
    elif space == "l1":
        l1 = torch.load(d["l1_cache"], map_location="cpu", weights_only=False); assert list(np.asarray(l1["offsets"])[: len(off)]) == list(off); X = l1["emb"][:N].reshape(N, -1); del l1
    elif space == "pix": X = torch.load(a.pix, map_location="cpu", weights_only=False)["x"][:N]
    return X, eps, T, off, N


def qual(xy, geo, ia, ib):
    if xy is None: return {"n": int(len(ia))}
    e = np.linalg.norm(xy[ia] - xy[ib], axis=1); g = geo.dist(xy[ia], xy[ib])
    return {"n": int(len(ia)), "xy_median": float(np.median(e)), "xy_mean": float(e.mean()), "xy_p90": float(np.quantile(e, .9)), "share_xy_le1": float((e <= 1).mean()),
            "share_xy_le2": float((e <= 2).mean()), "share_xy_gt4": float((e > 4).mean()), "geo_median": float(np.median(g)), "geo_mean": float(g.mean()), "share_geo_gt4": float((g > 4).mean()),
            "share_geo_gt8": float((g > 8).mean())}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--space", required=True, choices=["l2", "l1", "pix", "rand"]); ap.add_argument("--cache", required=True)
    ap.add_argument("--pix", default=None); ap.add_argument("--out", required=True); ap.add_argument("--q", default="0.1,0.5,0.9"); ap.add_argument("--knn", type=int, default=4)
    ap.add_argument("--max_episodes", type=int, default=0); ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--match", default=None, help="pairs file of the main space: for l1/pix keep the M closest pairs, for rand reuse the anchors; M = its pair count per threshold")
    ap.add_argument("--achunk", type=int, default=4096); ap.add_argument("--dchunk", type=int, default=250000); ap.add_argument("--K", type=int, default=2); ap.add_argument("--anchor_stride", type=int, default=0)
    a = ap.parse_args(); torch.set_grad_enabled(False)
    if a.device.startswith("cuda"):                                                                  # Dec 17: one mining at a time per GPU (4 at once ran a 44 GB L40S out of memory)
        import fcntl, socket; _lk = open(f"/scratch/js16012/tmp/sp_mine_{socket.gethostname()}_{os.environ.get('CUDA_VISIBLE_DEVICES', '0').replace(',', '-')}.lock", "w"); fcntl.flock(_lk, fcntl.LOCK_EX)
    t0 = time.time(); dev = a.device; g = torch.Generator().manual_seed(0); rng = np.random.default_rng(0)
    X, eps, T, off, N = feats(a.space, a); K = a.K; ep_of = np.repeat(np.arange(len(T)), T); t_of = np.arange(N) - off[ep_of]
    NOXY = bool(os.environ.get("NOXY")); xy = None if NOXY else C.state_xy("train", eps, T); geo = None if NOXY else C.Geo(xy); out = {"space": a.space, "N": N, "n_eps": len(T), "K": K, "cache": a.cache, "stats": {}, "pairs": {}, "thr": {}}
    i1 = np.nonzero(t_of + K < T[ep_of])[0]; i1s = rng.choice(i1, min(200000, len(i1)), replace=False)
    out["stats"]["within_1macro"] = qual(xy, geo, i1s, i1s + K); r = rng.integers(0, N, 200000); r2 = rng.integers(0, N, 200000); ok = ep_of[r] != ep_of[r2]
    out["stats"]["random_cross"] = qual(xy, geo, r[ok], r2[ok])
    M = torch.load(a.match, map_location="cpu", weights_only=False) if a.match else None
    if a.space == "rand":
        assert M is not None
        for name, (pa, pb) in M["pairs"].items():
            pa = np.asarray(pa); pb = rng.integers(0, N, len(pa)); bad = ep_of[pb] == ep_of[pa]
            while bad.any(): pb[bad] = rng.integers(0, N, int(bad.sum())); bad = ep_of[pb] == ep_of[pa]
            out["pairs"][name] = (pa.astype(np.int64), pb.astype(np.int64)); out["stats"][name] = qual(xy, geo, pa, pb); out["thr"][name] = float("nan")
    else:
        Xd = X.to(dev); d1 = (Xd[torch.as_tensor(i1s, device=dev)].float() - Xd[torch.as_tensor(i1s + K, device=dev)].float()).norm(dim=-1).cpu().numpy()
        qs = [float(q) for q in a.q.split(",")]; thr = {f"q{int(round(q * 100))}": float(np.quantile(d1, q)) for q in qs}; out["thr"] = thr
        out["stats"]["d1_quantiles"] = {str(q): float(np.quantile(d1, q)) for q in (.05, .1, .25, .5, .75, .9, .95)}
        anc = np.nonzero(t_of % (a.anchor_stride or K) == 0)[0]; ep_t = torch.as_tensor(ep_of, device=dev); nn_i = np.zeros((len(anc), a.knn), np.int64); nn_d = np.zeros((len(anc), a.knn), np.float32)
        sq = torch.cat([Xd[c : c + a.dchunk].float().square().sum(-1) for c in range(0, N, a.dchunk)])
        for s in range(0, len(anc), a.achunk):
            ai = torch.as_tensor(anc[s : s + a.achunk], device=dev); A = Xd[ai].float(); best_d = torch.full((len(ai), a.knn), float("inf"), device=dev); best_i = torch.zeros((len(ai), a.knn), dtype=torch.long, device=dev)
            for c in range(0, N, a.dchunk):
                Bm = Xd[c : c + a.dchunk].float(); d2 = sq[ai][:, None] + sq[c : c + a.dchunk][None] - 2 * A @ Bm.T; d2[ep_t[ai][:, None] == ep_t[c : c + a.dchunk][None]] = float("inf")
                v, ix = torch.topk(d2, a.knn, dim=1, largest=False); cd = torch.cat([best_d, v], 1); ci = torch.cat([best_i, ix + c], 1); v2, o = torch.topk(cd, a.knn, dim=1, largest=False); best_d, best_i = v2, ci.gather(1, o)
            ex = (A[:, None] - Xd[best_i].float()).norm(dim=-1); nn_i[s : s + len(ai)] = best_i.cpu().numpy(); nn_d[s : s + len(ai)] = ex.cpu().numpy()      # exact distances of the kept neighbours
            if (s // a.achunk) % 25 == 0: print(f"nn {s}/{len(anc)} {time.time() - t0:.0f}s", flush=True)
        out["anchors"], out["nn_i"], out["nn_d"] = anc, nn_i, nn_d; out["stats"]["nn1_all_anchors"] = qual(xy, geo, anc, nn_i[:, 0]); out["stats"]["nn1_dist_quantiles"] = {str(q): float(np.quantile(nn_d[:, 0], q)) for q in (.05, .25, .5, .75, .95)}
        fa = np.repeat(anc, a.knn); fb = nn_i.reshape(-1); fd = nn_d.reshape(-1)
        for name, tau in thr.items():
            keep = fd <= tau; out["stats"][f"own_rule_{name}"] = dict(qual(xy, geo, fa[keep], fb[keep]) if keep.any() else {"n": 0}, tau=tau, share_anchors=float((nn_d[:, 0] <= tau).mean()))
            if M is not None:                                                                         # rate matched: the m closest pairs, m = main count
                m = len(M["pairs"][name][0]); o = np.argsort(fd)[:m]; keep = np.zeros(len(fd), bool); keep[o] = True
            out["pairs"][name] = (fa[keep].astype(np.int64), fb[keep].astype(np.int64))
            out["stats"][name] = dict(qual(xy, geo, fa[keep], fb[keep]) if keep.any() else {"n": 0}, tau=tau, share_anchors=float(len(np.unique(fa[keep])) / len(anc)), max_d=float(fd[keep].max()) if keep.any() else None,
                                      dt_macro_mean=float(np.abs(t_of[fa[keep]] - t_of[fb[keep]]).mean() / K) if keep.any() else None)
    out["ep_start"] = off[ep_of].astype(np.int64); out["ep_end"] = (off[ep_of] + T[ep_of]).astype(np.int64); out["seconds"] = time.time() - t0
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True); torch.save(out, a.out + ".tmp"); os.replace(a.out + ".tmp", a.out)
    json.dump({"space": a.space, "thr": out["thr"], "stats": out["stats"], "seconds": out["seconds"], "N": N}, open(a.out + ".json", "w"), indent=1)
    if dev.startswith("cuda"): print(f"GPUMEM mining peak {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GiB ({a.space}, N {N}, D {X.shape[1]})", flush=True)
    print("MINED " + json.dumps({"space": a.space, "thr": out["thr"], "stats": out["stats"]}), flush=True)


if __name__ == "__main__":
    main()
