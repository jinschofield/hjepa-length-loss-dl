"""Dec 16 (droid16, Task 3): held-out-lab subsets of the DROID caches.
Lab of a cached episode: droid_cache.py defines the episode id as a position in the seed-0 permutation of the split's CSV; the CSV path is
droid_256p/1.0.1/<LAB>/<success|failure>/<date>/<episode>.  Held-out labs (fixed by rule in the pre-registration): CLVR, IPRL, RAD, RPL.
Writes, for view in (l1 = 384-d level-1 latent, l2 = authors' level-2 window-1 latent):
  <out>/<view>_train.pt   cached episodes of the 9 training labs minus the ID validation episodes
  <out>/<view>_idval.pt   200 random episodes (T >= 70) of the training labs      <out>/<view>_oodval.pt  200 random episodes (T >= 70) of the held-out labs
  <out>/<view>_val64id.pt / _val64ood.pt   the existing 64 validation episodes split by lab
  <out>/split.json        episode ids, labs, counts"""
import json, os, sys, numpy as np, torch
OUT = sys.argv[1]; H = "/scratch/js16012/hjepa_home"; C = "/scratch/js16012/baselines/distance_droid/cache"; os.makedirs(OUT, exist_ok=True)
HELD = ["CLVR", "IPRL", "RAD", "RPL"]; N_EVAL, MIN_T, SEED = 200, 70, 0


def labs_of(csv, eps):
    paths = [l.split()[0] for l in open(f"{H}/droid/{csv}") if l.strip()]; perm = np.random.default_rng(0).permutation(len(paths))
    return np.array([paths[perm[int(e)]].split("/")[2] for e in eps])


def subset(d, idx, labs):
    z = d["emb"] if "emb" in d else d["z"]; T = np.asarray(d["T2"] if "T2" in d else d["T"]); off = np.asarray(d["offsets"])
    zz = torch.cat([z[int(off[i]): int(off[i]) + int(T[i])] for i in idx]); Ts = T[idx]
    return {"eps": np.asarray(d["eps"])[idx], "T": Ts, "offsets": np.concatenate([[0], np.cumsum(Ts)]), "z": zz, "D": int(zz.shape[1]), "labs": labs[idx].tolist(),
            "enc_hash": d.get("enc_hash", "droid_hjepa_l2_seed1_L1")}


info = {"held_out_labs": HELD, "n_eval": N_EVAL, "min_T": MIN_T, "seed": SEED}
for view, trp, vap in (("l1", f"{H}/l3cache/droid_l1_train.pt", f"{H}/l3cache/droid_l1_val.pt"), ("l2", f"{C}/droid_l2w1_train.pt", f"{C}/droid_l2w1_val.pt")):
    d = torch.load(trp, map_location="cpu", weights_only=False); eps = np.asarray(d["eps"]); T = np.asarray(d["T2"] if "T2" in d else d["T"]); labs = labs_of("droid_paths_minus16_256p.csv", eps)
    held = np.isin(labs, HELD); rng = np.random.default_rng(SEED)
    idv = np.sort(rng.choice(np.nonzero(~held & (T >= MIN_T))[0], N_EVAL, replace=False)); oodv = np.sort(rng.choice(np.nonzero(held & (T >= MIN_T))[0], N_EVAL, replace=False))
    tr = np.setdiff1d(np.nonzero(~held)[0], idv)
    assert not set(tr) & set(idv) and not set(tr) & set(oodv) and not held[tr].any() and held[oodv].all()
    for name, idx in (("train", tr), ("idval", idv), ("oodval", oodv)):
        s = subset(d, idx, labs); torch.save(s, f"{OUT}/{view}_{name}.pt"); print(f"{view} {name}: {len(idx)} episodes, {tuple(s['z'].shape)} states, T median {np.median(s['T']):.0f} mean {s['T'].mean():.1f}", flush=True)
    this = {"train_eps": eps[tr].tolist(), "idval_eps": eps[idv].tolist(), "oodval_eps": eps[oodv].tolist(),
            "cached_per_lab": {l: int((labs == l).sum()) for l in sorted(set(labs))}, "idval_per_lab": {l: int((labs[idv] == l).sum()) for l in sorted(set(labs[idv]))},
            "oodval_per_lab": {l: int((labs[oodv] == l).sum()) for l in sorted(set(labs[oodv]))}, "T_median": {"idval": float(np.median(T[idv])), "oodval": float(np.median(T[oodv]))}}
    del d
    v = torch.load(vap, map_location="cpu", weights_only=False); vl = labs_of("droid_val_indist_256p.csv", np.asarray(v["eps"])); vh = np.isin(vl, HELD)
    for name, idx in (("val64id", np.nonzero(~vh)[0]), ("val64ood", np.nonzero(vh)[0])):
        s = subset(v, idx, vl); torch.save(s, f"{OUT}/{view}_{name}.pt"); print(f"{view} {name}: {len(idx)} episodes, {tuple(s['z'].shape)} states", flush=True)
    this["val64_per_lab"] = {l: int((vl == l).sum()) for l in sorted(set(vl))}
    if "split" in info: assert info["split"]["train_eps"] == this["train_eps"] and info["split"]["oodval_eps"] == this["oodval_eps"], "views disagree on the split"
    info["split"] = this
json.dump(info, open(f"{OUT}/split.json", "w")); print("cached per lab", info["split"]["cached_per_lab"]); print("idval per lab", info["split"]["idval_per_lab"]); print("oodval per lab", info["split"]["oodval_per_lab"]); print("val64 per lab", info["split"]["val64_per_lab"])
