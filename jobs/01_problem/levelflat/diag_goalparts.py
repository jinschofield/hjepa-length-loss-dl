"""Dec 17: WHAT does the planner's goal cost track, and how incremental is the task?  CPU only, nothing trained, read-only.
Prediction filed first: /scratch/js16012/tmp/bypass/goalparts_prediction_dec17.md
Cost = squared level-2 distance / that of random cross-episode pairs (as diag_levelflat).  Real parts of a (state, goal) pair:
  Push-T: dp = pusher distance (px), db = block position distance (px), da = block angle difference (deg, wrapped),
          tol = max(sqrt(dp^2 + db^2) / 20, da / 20): the benchmark's success rule in tolerance units (success iff tol < 1).
  mazes:  dxy only.
usage: diag_goalparts.py ENV TAG"""
import glob, json, os, sys, numpy as np, torch, h5py
sys.path.insert(0, "/scratch/js16012/H-JEPA_official/h_jepa")
from train_l3 import Cache
torch.set_num_threads(8)
H = os.environ["HJEPA_HOME"]; env, tag = sys.argv[1], sys.argv[2]; P = "" if env == "ant" else env + "_"; rng = np.random.default_rng(0)
ARMS = os.environ.get("GP_ARMS", f"{P}l2o_fixed2 {P}l2o_rand_uni {P}l2o_fact_fixed2_resid {P}l2o_fact_uni_resid").split()
SRC = {"pusht": [("val", "pusht_l1_val.pt", f"{H}/pusht_expert_val.h5"), ("train", "pusht_l1_train.pt", f"{H}/pusht_expert_train.h5")],
       "ant": [("val", "l1_val.pt", f"{H}/visual_antmaze_medium_stitch_val.h5")], "fourroom": [("val", "fourroom_l1_val.pt", f"{H}/fourroom_tp35_d1_val.h5")]}[env]
EVAL = (f"{H}/l3cache/evaltraj_{env}_l1.pt", f"{H}/evaltraj_{env}.h5")
def ckpt(arm):
    c = [p for p in glob.glob(f"{H}/ckpts/{env}/{arm}/seed42/*_object.ckpt") if "_epoch_" not in p]; return c[0] if c else None
def enc(j, x):
    out = []
    with torch.no_grad():
        for c in range(0, len(x), 4096): out.append(j.encoder.encode_info({"x": x[c:c + 4096][:, None]}, key="x")["embed"].reshape(len(x[c:c + 4096]), -1).float())
    return torch.cat(out)
def rank(x): x = np.asarray(x, float); r = np.empty(len(x)); r[x.argsort(kind="mergesort")] = np.arange(len(x)); return (r - r.mean()) / (r.std() + 1e-9)
def sp(a, b): return float(np.corrcoef(rank(a), rank(b))[0, 1]) if len(a) > 30 else None
def real_of(f):
    if env == "pusht": return f["state"][:, :5].astype(np.float64)
    return f["xy"][:].astype(np.float64)
def parts(a, b):
    if env == "pusht":
        dp = np.linalg.norm(a[:, :2] - b[:, :2], axis=1); db = np.linalg.norm(a[:, 2:4] - b[:, 2:4], axis=1); da = np.abs(a[:, 4] - b[:, 4]) % (2 * np.pi); da = np.degrees(np.minimum(da, 2 * np.pi - da))
        return {"dp": dp, "db": db, "da": da, "tol": np.maximum(np.sqrt(dp ** 2 + db ** 2) / 20, da / 20)}
    return {"dxy": np.linalg.norm(a - b, axis=1)}
def load(cache_name, h5, maxep, maxw=24):
    vc = Cache(cache_name if cache_name.startswith("/") else f"{H}/l3cache/{cache_name}", "cpu"); f = h5py.File(h5, "r"); R = real_of(f); OFF = f["ep_offset"][:]; LEN = f["ep_len"][:]
    eps = sorted(vc.eps); eps = [eps[i] for i in rng.permutation(len(eps))[:maxep]]; Z, S, ch, cur, fss = [], [], [], 0, []
    for e in eps:
        T = vc.T2[e]
        if T < 4 or e >= len(LEN): continue
        fs = int(LEN[e]) // T; fss.append(fs)
        if fs < 1: continue
        n = min(T, maxw) if maxw else T; s = int(rng.integers(0, T - n + 1)) if maxw else 0
        Z.append(vc.emb[vc.off[e] + s: vc.off[e] + s + n].float()); S.append(R[OFF[e] + (s + np.arange(n)) * fs]); ch.append((cur, n)); cur += n
    print(cache_name, "episodes", len(ch), "states", cur, "frames per step", sorted(set(fss)), flush=True)
    return torch.cat(Z), np.concatenate(S), ch
def binned(x, d, edges, nmin=60):
    o = []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (x >= a) & (x < b)
        if m.sum() >= nmin: o.append([float(np.median(x[m])), float(np.median(d[m])), int(m.sum())])
    return o
def r90(c):
    if len(c) < 4: return None
    x, y = np.array([v[0] for v in c]), np.array([v[1] for v in c]); q = max(2, len(x) // 4); plat = float(np.median(y[-q:])); i = int(np.nonzero(y >= 0.9 * plat)[0][0])
    x0, y0 = (x[i - 1], y[i - 1]) if i > 0 else (0.0, 0.0)
    return {"plateau": plat, "r90": float(x0 + (0.9 * plat - y0) / max(y[i] - y0, 1e-9) * (x[i] - x0)) if y[i] > y0 else float(x[i])}

models = {}
for a in ARMS:
    c = ckpt(a)
    if c is None: print("skip", a, flush=True); continue
    models[a] = torch.load(c, map_location="cpu", weights_only=False).eval().get_level(2); print("loaded", a, flush=True)
rep = {"env": env, "arms": list(models)}
# ---------------------------------------------------------------- pooled within-episode pairs
Zs, Ss, chs, base_off = [], [], [], 0
for name, cn, h5 in SRC:
    try: Z, S, ch = load(cn, h5, 3000 if name == "train" else 10 ** 9)
    except Exception as ex: print("source failed", name, repr(ex)[:200], flush=True); continue
    Zs.append(Z); Ss.append(S); chs += [(c + base_off, n) for c, n in ch]; base_off += len(Z)
Z = torch.cat(Zs); S = np.concatenate(Ss)
ia, ib = [], []
for c, n in chs:
    i, j = np.triu_indices(n, 1); ia.append(c + i); ib.append(c + j)
ia, ib = np.concatenate(ia), np.concatenate(ib)
if len(ia) > 1500000: k = rng.permutation(len(ia))[:1500000]; ia, ib = ia[k], ib[k]
gap = ib - ia; pr = parts(S[ia], S[ib]); ca, cb = rng.integers(0, len(Z), 300000), rng.integers(0, len(Z), 300000)
print("pairs", len(ia), flush=True)
# per top-level step (2 level-1 steps): how much each part changes
rep["per_top_step"] = {k: {"median": float(np.median(v[gap == 2])), "mean": float(v[gap == 2].mean()), "p90": float(np.percentile(v[gap == 2], 90))} for k, v in pr.items()}
rep["per_top_step_len3"] = {k: {"median": float(np.median(v[gap == 3])), "mean": float(v[gap == 3].mean()), "p90": float(np.percentile(v[gap == 3], 90))} for k, v in pr.items()}
# ---------------------------------------------------------------- evaluation expert trips (start -> goal = last state)
ez, es, ech = load(EVAL[0], EVAL[1], 10 ** 9, maxw=0)
st = np.array([c for c, n in ech]); go = np.array([c + n - 1 for c, n in ech]); tp = parts(es[st], es[go])
rep["task"] = {k: {"median": float(np.median(v)), "q25": float(np.percentile(v, 25)), "q75": float(np.percentile(v, 75))} for k, v in tp.items()}
rep["task"]["trip_steps_median"] = float(np.median([n - 1 for c, n in ech]))
if env == "pusht":
    rep["task"]["share_tol_set_by_angle"] = float((tp["da"] / 20 > np.sqrt(tp["dp"] ** 2 + tp["db"] ** 2) / 20).mean())
    rep["task"]["in_tolerances"] = {"dp": float(np.median(tp["dp"]) / 20), "db": float(np.median(tp["db"]) / 20), "da": float(np.median(tp["da"]) / 20)}
rep["top_steps_needed"] = {k: float(rep["task"][k]["median"] / max(rep["per_top_step"][k]["mean"], 1e-9)) for k in pr}
# path shape on the expert trips: is progress monotone in each part?
mono = {k: {"far": [], "near": []} for k in list(pr) + ["path_over_net"]}
for c, n in ech:
    g = np.repeat(es[c + n - 1][None], n, 0); q = parts(es[c: c + n], g); left = n - 1 - np.arange(n)
    for k, v in q.items():
        dec = v[1:] < v[:-1] - 1e-9
        mono[k]["far"] += dec[left[:-1] > 4].tolist(); mono[k]["near"] += dec[left[:-1] <= 4].tolist()
rep["expert_monotone"] = {k: {s: (float(np.mean(v[s])) if v[s] else None) for s in ("far", "near")} for k, v in mono.items() if k != "path_over_net"}
if env == "pusht":
    po = []
    for c, n in ech:
        x = es[c: c + n]; net = np.linalg.norm(x[-1, :2] - x[0, :2]); po.append(np.linalg.norm(np.diff(x[:, :2], axis=0), axis=1).sum() / max(net, 1e-6))
    rep["pusher_path_over_net_median"] = float(np.median(po))
else:
    po = []
    for c, n in ech:
        x = es[c: c + n]; po.append(np.linalg.norm(np.diff(x, axis=0), axis=1).sum() / max(np.linalg.norm(x[-1] - x[0]), 1e-6))
    rep["xy_path_over_net_median"] = float(np.median(po))
# ---------------------------------------------------------------- per model: what the cost tracks
rep["models"] = {}
for a, j in models.items():
    L = enc(j, Z); d = ((L[torch.as_tensor(ia)] - L[torch.as_tensor(ib)]) ** 2).sum(-1).numpy(); base = float(np.median(((L[torch.as_tensor(ca)] - L[torch.as_tensor(cb)]) ** 2).sum(-1).numpy())); d = d / base
    r = {"random_pair_sq": base}
    keys = [k for k in pr if k != "tol"]
    for nm, mk in (("all", gap > 0), ("far_gap6plus", gap >= 6), ("near_gap1to4", gap <= 4)):
        X = np.stack([rank(pr[k][mk]) for k in keys], 1); y = rank(d[mk]); beta, *_ = np.linalg.lstsq(X, y, rcond=None); r2 = 1 - ((y - X @ beta) ** 2).sum() / (y ** 2).sum()
        r["rank_reg_" + nm] = {"beta": {k: float(b) for k, b in zip(keys, beta)}, "r2": float(r2), "spearman": {k: sp(pr[k][mk], d[mk]) for k in pr}, "n": int(mk.sum())}
    if env == "pusht":
        r["cost_vs_tol"] = binned(pr["tol"], d, np.array([0, .5, 1, 1.5, 2, 3, 4, 5, 6, 8, 10, 13, 16, 20, 1e9])); r["tol_r90"] = r90(r["cost_vs_tol"])
        still = (pr["db"] < 3) & (pr["da"] < 2); r["pusher_only"] = binned(pr["dp"][still], d[still], np.array([0, 10, 20, 40, 60, 90, 130, 180, 250, 1e9])); r["n_pusher_only"] = int(still.sum())
        nearp = pr["dp"] < 40; r["angle_pusher_near"] = binned(pr["da"][nearp & (pr["db"] < 20)], d[nearp & (pr["db"] < 20)], np.array([0, 2, 5, 10, 20, 30, 45, 60, 90, 181]))
        grid = {}
        for lo, hi in ((0, 10), (10, 25), (25, 40), (40, 90), (90, 1e9)):
            for plo, phi in ((0, 40), (60, 1e9)):
                m = (pr["db"] >= lo) & (pr["db"] < hi) & (pr["dp"] >= plo) & (pr["dp"] < phi)
                grid[f"db{lo}-{hi}_dp{plo}-{phi}"] = binned(pr["da"][m], d[m], np.array([0, 10, 20, 40, 60, 181]), nmin=40)
        r["angle_by_blockpos_pusher"] = grid
        r["angle_any"] = binned(pr["da"], d, np.array([0, 2, 5, 10, 20, 30, 45, 60, 90, 120, 181])); r["blockpos_any"] = binned(pr["db"], d, np.array([0, 3, 10, 20, 30, 45, 60, 90, 130, 1e9]))
    else:
        r["cost_vs_dxy"] = binned(pr["dxy"], d, np.quantile(pr["dxy"], np.linspace(0, 1, 15)))
    # expert trips: cost to goal, monotone share and cost left at k steps
    Le = enc(j, ez); dec = {"far": [], "near": []}; left_at = {k: [] for k in (1, 2, 4, 8, 12)}
    for c, n in ech:
        s = Le[c: c + n]; v = ((s - s[-1:]) ** 2).sum(-1).numpy(); left = n - 1 - np.arange(n); dd = v[1:] < v[:-1]
        dec["far"] += dd[left[:-1] > 4].tolist(); dec["near"] += dd[left[:-1] <= 4].tolist()
        for k in left_at:
            if n - 1 > k: left_at[k].append(float(v[-1 - k] / max(v[0], 1e-9)))
    r["expert_cost_monotone"] = {s: float(np.mean(v)) for s, v in dec.items() if v}; r["expert_sqcost_left"] = {k: (float(np.median(v)) if v else None) for k, v in left_at.items()}
    r["task_cost_over_random"] = float(np.median(((Le[torch.as_tensor(st)] - Le[torch.as_tensor(go)]) ** 2).sum(-1).numpy()) / base)
    rep["models"][a] = r; print("done", a, flush=True)
if os.environ.get("GP_HEADS") and env == "pusht":                                                     # Dec 17: learned distances on the first arm's latents
    import importlib.util as _ilu
    _sp = _ilu.spec_from_file_location("_dh", "/scratch/js16012/baselines/distance/heads.py"); _m = _ilu.module_from_spec(_sp); _sp.loader.exec_module(_m)
    a0 = list(models)[0]; L = enc(models[a0], Z); Le = enc(models[a0], ez); rep["heads"] = {"on": a0}
    def hd(h, A, B, pw):
        o = []
        with torch.no_grad():
            for c in range(0, len(A), 65536): o.append(h.distance(A[c:c + 65536], B[c:c + 65536]).float() ** pw)
        return torch.cat(o).numpy()
    for item in os.environ["GP_HEADS"].split():
        nm, pw, path = item.split(":"); pw = float(pw); _mm = _m
        if "t2g" in path: _s2 = _ilu.spec_from_file_location("_dh2", "/scratch/js16012/baselines/distance_t2g/heads.py"); _mm = _ilu.module_from_spec(_s2); _s2.loader.exec_module(_mm)
        h, ck = _mm.load_head(path); tia, tib = torch.as_tensor(ia), torch.as_tensor(ib)
        d = hd(h, L[tia], L[tib], pw); base = float(np.median(hd(h, L[torch.as_tensor(ca)], L[torch.as_tensor(cb)], pw))); d = d / base; r = {"kind": ck["kind"], "pow": pw, "random_pair": base}
        grid = {}
        for lo, hi in ((0, 10), (10, 25), (25, 40), (40, 90), (90, 1e9)):
            for plo, phi in ((0, 40), (60, 1e9)):
                m = (pr["db"] >= lo) & (pr["db"] < hi) & (pr["dp"] >= plo) & (pr["dp"] < phi)
                grid[f"db{lo}-{hi}_dp{plo}-{phi}"] = binned(pr["da"][m], d[m], np.array([0, 10, 20, 40, 60, 181]), nmin=40)
        r["angle_by_blockpos_pusher"] = grid; r["cost_vs_tol"] = binned(pr["tol"], d, np.array([0, .5, 1, 1.5, 2, 3, 4, 5, 6, 8, 10, 13, 16, 20, 1e9])); r["tol_r90"] = r90(r["cost_vs_tol"])
        dec = {"far": [], "near": []}; left_at = {k: [] for k in (1, 2, 4, 8, 12)}
        for c, n in ech:
            v = hd(h, Le[c: c + n], Le[c + n - 1: c + n].expand(n, -1), pw); left = n - 1 - np.arange(n); dd = v[1:] < v[:-1]
            dec["far"] += dd[left[:-1] > 4].tolist(); dec["near"] += dd[left[:-1] <= 4].tolist()
            for k in left_at:
                if n - 1 > k: left_at[k].append(float(v[-1 - k] / max(v[0], 1e-9)))
        r["expert_monotone"] = {s_: float(np.mean(v)) for s_, v in dec.items() if v}; r["expert_left"] = {k: float(np.median(v)) for k, v in left_at.items() if v}
        r["task_over_random"] = float(np.median(hd(h, Le[torch.as_tensor(st)], Le[torch.as_tensor(go)], pw)) / base)
        rep["heads"][nm] = r; print("done head", nm, flush=True)
out = f"{H}/results/diag/goalparts_{env}_{tag}.json"; json.dump(rep, open(out, "w"), indent=1); print("saved", out, flush=True)
