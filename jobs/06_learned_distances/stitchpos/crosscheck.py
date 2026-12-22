"""Dec 16: cross-episode check of distance heads on the VALIDATION split (never fitted, never mined). Pairs of states from DIFFERENT
validation episodes; truth = maze geodesic between their true xy (grid built from training xy only). Reports Spearman(head, geodesic),
AUC(near <= 2 vs far >= 8 units), mean head distance by geodesic bin, and the same for the planner's squared latent distance.
  python crosscheck.py --out x.json name=head.pt ..."""
import argparse, json, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, "/scratch/js16012/baselines/distance")
import sp_common as C, heads as HD
from scipy.stats import spearmanr


def auc(neg, pos):
    from scipy.stats import rankdata
    r = rankdata(np.concatenate([neg, pos])); return float((r[len(neg):].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--n", type=int, default=40000); ap.add_argument("heads", nargs="*")
    ap.add_argument("--val", default=C.H + "/l3cache/dist_ant_s42_l2z_val.pt"); ap.add_argument("--train", default=C.H + "/l3cache/dist_ant_s42_l2z_train.pt")
    a = ap.parse_args(); torch.set_grad_enabled(False); rng = np.random.default_rng(0)
    tr = torch.load(a.train, map_location="cpu", weights_only=False); geo = C.Geo(C.state_xy("train", np.asarray(tr["eps"]), np.asarray(tr["T"]))); del tr
    va = torch.load(a.val, map_location="cpu", weights_only=False); T = np.asarray(va["T"]); xy = C.state_xy("val", np.asarray(va["eps"]), T); ep = np.repeat(np.arange(len(T)), T); N = len(ep)
    i, j = rng.integers(0, N, a.n), rng.integers(0, N, a.n); ok = ep[i] != ep[j]; i, j = i[ok], j[ok]; g = geo.dist(xy[i], xy[j]); z = va["z"].float(); s, t = z[i], z[j]
    bins = [(0, 2), (2, 4), (4, 8), (8, 12), (12, 16), (16, 24), (24, 99)]; rep = {"n_pairs": int(len(i)), "geo_bins": [f"{lo}-{hi}" for lo, hi in bins], "n_by_bin": [int(((g >= lo) & (g < hi)).sum()) for lo, hi in bins]}

    def score(d):
        d = np.asarray(d, np.float64); return {"spearman_geo": float(spearmanr(d, g).correlation), "auc_near2_far8": auc(d[g <= 2], d[g >= 8]) if (g <= 2).sum() > 5 else None,
                                               "spearman_far_only_ge8": float(spearmanr(d[g >= 8], g[g >= 8]).correlation), "d_by_geo_bin": [float(d[(g >= lo) & (g < hi)].mean()) if ((g >= lo) & (g < hi)).any() else None for lo, hi in bins]}
    rep["latent_sq"] = score(((s - t) ** 2).sum(-1).numpy())
    for h in a.heads:
        name, path = h.split("=", 1)
        if not os.path.exists(path): print("missing", path); continue
        hd, ck = HD.load_head(path); assert ck["din"] == s.shape[1], (name, ck["din"], s.shape); rep[name] = score(torch.cat([hd.distance(s[c : c + 4096], t[c : c + 4096]) for c in range(0, len(i), 4096)]).numpy())
        print("CROSS", name, json.dumps(rep[name]), flush=True)
    print("CROSS latent_sq", json.dumps(rep["latent_sq"])); json.dump(rep, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
