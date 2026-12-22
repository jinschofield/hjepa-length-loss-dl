"""Dec 16: does the planner's goal distance get flatter as you go up the hierarchy?  CPU only, validation and expert trips only, nothing trained.
Prediction filed first: /scratch/js16012/tmp/bypass/levelflat_prediction_dec16.md
Each level's score is the squared distance in that level's own state (JEPA.criterion): level 1 = the level-1 latent, level 2 = enc2(level-1 latent),
level 3 (AntMaze, l3_fixed2 on the authors' level 2) = enc3(level-2 state).  enc2 is a per-state map, so level 2 is read at every level-1 step:
both levels at EQUAL real distance.  Real distance = xy in median level-1 moves (ant, fourroom) and elapsed level-1 steps (all).
  curve  C(r) = median score of same-trajectory pairs at real distance r / median score of random pairs from different episodes
  r90    smallest r with C >= 0.9 x plateau (plateau = median C over the top quarter of the measured bins)
  rho    Spearman(score, real distance) for near (< 4) and far (> 10) pairs
  trip   |s_i - goal| / |start - goal| (norm) against real distance left / total, validation windows of N steps and the evaluation expert trips
usage: diag_levelflat.py ENV TAG     (LF_QUICK=1: small sample)"""
import glob, json, os, sys, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_l3 import Cache
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 8)))
H = os.environ["HJEPA_HOME"]; env, tag = sys.argv[1], sys.argv[2]; QUICK = bool(int(os.environ.get("LF_QUICK", 0)))
P = "" if env == "ant" else env + "_"
CFG = {"ant": dict(cache="l1_val.pt", h5="visual_antmaze_medium_stitch_val.h5", trip=[18, 16]), "fourroom": dict(cache="fourroom_l1_val.pt", h5="fourroom_tp35_d1_val.h5", trip=[24, 16]),
       "cube": dict(cache="cube_l1_val.pt", h5=None, trip=[4, 8, 16]), "pusht": dict(cache="pusht_l1_val.pt", h5=None, trip=[16]), "scene": dict(cache="scene_l1_val.pt", h5=None, trip=[4, 16])}[env]
ARMS = [a for a in (f"{P}l2o_fixed2", f"{P}l2o_fixed2_ts43", f"{P}l2o_fixed2_ts44")]
if os.environ.get("LF_H5"): CFG["h5"] = os.environ["LF_H5"]                                    # Dec 17: opt-in real-distance file (keys xy, ep_offset, ep_len), relative to HJEPA_HOME
if os.environ.get("LF_ARMS"): ARMS = os.environ["LF_ARMS"].split()                           # Dec 17: other level-2 arms on the same pairs (default unchanged)
MAXW = 64; NEP = 300 if QUICK else 4000; PAIRS = 60 if QUICK else 240; NEAR, FAR = 4.0, 10.0
rng = np.random.default_rng(0)

def ckpt(arm):
    c = [p for p in glob.glob(f"{H}/ckpts/{env}/{arm}/seed42/*_object.ckpt") if "_epoch_" not in p]; return c[0] if c else None
def enc(j, x):
    out = []
    with torch.no_grad():
        for c in range(0, len(x), 4096): out.append(j.encoder.encode_info({"x": x[c:c + 4096][:, None]}, key="x")["embed"].reshape(len(x[c:c + 4096]), -1).float())
    return torch.cat(out)
def rank(x): x = np.asarray(x, float); r = np.empty(len(x)); r[x.argsort(kind="mergesort")] = np.arange(len(x)); return r
def spear(a, b): return float(np.corrcoef(rank(a), rank(b))[0, 1]) if len(a) > 30 else None
def sq(S, i, k):
    o = []
    for c in range(0, len(i), 100000): o.append(((S[i[c:c + 100000]] - S[k[c:c + 100000]]) ** 2).sum(-1))
    return torch.cat(o).numpy()
def curve(real, d, edges, base, nmin=150):
    r, c, n = [], [], []
    for a, b in zip(edges[:-1], edges[1:]):
        mk = (real >= a) & (real < b)
        if mk.sum() >= nmin: r.append(float(np.median(real[mk]))); c.append(float(np.median(d[mk]) / base)); n.append(int(mk.sum()))
    return {"r": r, "C": c, "n": n}
def r90(cv):
    r, c = np.array(cv["r"]), np.array(cv["C"])
    if len(r) < 4: return {}
    q = max(2, len(r) // 4); plat = float(np.median(c[-q:])); mid = float(np.median(c[len(r) // 2 - q // 2: len(r) // 2 - q // 2 + q])); hit = np.nonzero(c >= 0.9 * plat)[0]; i = int(hit[0])
    r0, c0 = (r[i - 1], c[i - 1]) if i > 0 else (0.0, 0.0)
    x = float(r0 + (0.9 * plat - c0) / max(c[i] - c0, 1e-9) * (r[i] - r0)) if c[i] > c0 else float(r[i])
    return {"plateau": plat, "r90": x, "top_over_mid": plat / max(mid, 1e-9), "r_max": float(r[-1])}

def collect(vc, h5name, step_frames_of=None, maxw=MAXW):
    """Sample same-trajectory chunks from a cache.  Returns flat state tensor Z, per-state episode id, chunk list (start, n), xy (or None), typical xy move per cache step."""
    eps = list(vc.eps); rng.shuffle(eps); eps = eps[:NEP]; idx, ep, chunks, xy = [], [], [], []; cur = 0
    f = None
    if h5name:
        import h5py; f = h5py.File(f"{H}/{h5name}", "r"); XY = f["xy"][:]; OFF = f["ep_offset"][:]; LEN = f["ep_len"][:]
    fss = []
    for e in eps:
        T = vc.T2[e]
        if T < 6: continue
        for _ in range(1 if T <= maxw else min(3, T // maxw + 1)):
            n = min(T, maxw); s = int(rng.integers(0, T - n + 1)); idx.append(vc.off[e] + s + np.arange(n)); ep.append(np.full(n, e)); chunks.append((cur, n)); cur += n
            if f is not None: fs = int(LEN[e]) // T; fss.append(fs); xy.append(XY[OFF[e] + (s + np.arange(n)) * fs])
    idx = torch.as_tensor(np.concatenate(idx)); Z = vc.emb[idx].float(); ep = np.concatenate(ep)
    xy = np.concatenate(xy).astype(np.float64) if f is not None else None
    typ = None
    if xy is not None:
        mv = np.concatenate([np.linalg.norm(xy[c + 1: c + n] - xy[c: c + n - 1], axis=1) for c, n in chunks]); typ = float(np.median(mv)); typ = float(os.environ.get("LF_TYP", typ)); print("frames per cache step", sorted(set(fss)), "typical xy move per cache step", round(typ, 4), flush=True)
    print("chunks", len(chunks), "states", len(Z), "dim", Z.shape[1], "episode length (cache steps) quartiles", np.percentile([vc.T2[e] for e in vc.eps], [0, 25, 50, 75, 100]).tolist(), flush=True)
    return Z, ep, chunks, xy, typ

def pairs(chunks, ep):
    ia, ib = [], []
    for c, n in chunks:
        t = rng.integers(1, n, PAIRS); i = (rng.random(PAIRS) * (n - t)).astype(int); ia.append(c + i); ib.append(c + i + t)
    ia, ib = np.concatenate(ia), np.concatenate(ib); N = len(ep); ca, cb = rng.integers(0, N, 400000), rng.integers(0, N, 400000); k = ep[ca] != ep[cb]
    return ia, ib, ca[k], cb[k]

def analyse(levels, ep, chunks, xy, typ, unit_steps, trips):
    """levels {name: (S flat states, own step in cache steps)}; unit_steps = level-1 steps per cache step.  Returns {name: measures}."""
    ia, ib, ca, cb = pairs(chunks, ep); tau = (ib - ia).astype(float) * unit_steps; out = {}
    t_edges = np.arange(0.5, MAXW * unit_steps + 1, unit_steps); x_edges = np.array([0, .5, 1, 1.5, 2, 2.5, 3, 4, 5, 6, 7, 8, 10, 12, 14, 17, 20, 24, 28, 34, 40, 50, 60, 80, 1e9])
    if xy is not None: dxy = np.linalg.norm(xy[ia] - xy[ib], axis=1) / (typ / unit_steps); cxy = np.linalg.norm(xy[ca] - xy[cb], axis=1) / (typ / unit_steps)
    for name, (S, own) in levels.items():
        d = sq(S, torch.as_tensor(ia), torch.as_tensor(ib)); dc = sq(S, torch.as_tensor(ca), torch.as_tensor(cb)); base = float(np.median(dc)); own1 = own * unit_steps
        r = {"own_step_l1": own1, "random_pair_sq": base, "n_within": int(len(d)), "n_cross": int(len(dc))}
        r["time"] = curve(tau, d, t_edges, base); r["time_r90"] = r90(r["time"])
        r["rho_time"] = {"near": spear(tau[tau < NEAR], d[tau < NEAR]), "far": spear(tau[tau > FAR], d[tau > FAR]), "all": spear(tau, d)}
        if xy is not None:
            r["xy_moves_by_time"] = curve(tau, dxy, t_edges, 1.0)                                    # median xy distance (level-1 moves) of pairs tau level-1 steps apart
            r["xy"] = curve(dxy, d, x_edges, base); r["xy_r90"] = r90(r["xy"]); r["xy_cross"] = curve(cxy, dc, x_edges, base); r["xy_cross_r90"] = r90(r["xy_cross"])
            r["rho_xy"] = {"near": spear(dxy[dxy < NEAR], d[dxy < NEAR]), "far": spear(dxy[dxy > FAR], d[dxy > FAR]), "all": spear(dxy, d),
                           "cross_near": spear(cxy[cxy < NEAR], dc[cxy < NEAR]), "cross_far": spear(cxy[cxy > FAR], dc[cxy > FAR]), "n_far": int((dxy > FAR).sum()), "n_near": int((dxy < NEAR).sum())}
        r["trip"] = {}
        for N in trips:                                                    # validation windows of N level-1 steps, goal = last state
            n = int(round(N / unit_steps)); st = np.array([c + int(rng.integers(0, m - n)) for c, m in chunks if m > n])
            if len(st) < 50: continue
            W = S[torch.as_tensor(st[:, None] + np.arange(n + 1)[None])]; lat = ((W - W[:, -1:]).norm(dim=-1) / (W[:, 0] - W[:, -1]).norm(dim=-1, keepdim=True).clamp_min(1e-6)).numpy()
            tr = {"n": int(len(st)), "steps_left": [float(x) for x in (n - np.arange(n + 1)) * unit_steps], "lat_by_step": np.median(lat, 0).tolist(), "time_frac": ((n - np.arange(n + 1)) / n).tolist()}
            if xy is not None:
                X = xy[st[:, None] + np.arange(n + 1)[None]]; d0 = np.linalg.norm(X[:, 0] - X[:, -1], axis=1); ok = d0 >= 4 * typ / unit_steps; rf = np.linalg.norm(X - X[:, -1:], axis=2) / np.maximum(d0[:, None], 1e-9)
                tr["n_xy"] = int(ok.sum()); tr["xy_frac_by_step"] = np.median(rf[ok], 0).tolist(); tr["lat_by_step_xy_trips"] = np.median(lat[ok], 0).tolist()
                e = np.linspace(0, 1.2, 13); b = curve(rf[ok].ravel(), lat[ok].ravel(), e, 1.0, nmin=40); tr["xy_binned"] = {"real_frac": b["r"], "lat_frac": b["C"], "n": b["n"]}
            r["trip"][str(N)] = tr
        out[name] = r
    return out

def expert(levels_fn, unit_steps=1):
    """Evaluation expert trips (read only): start = first state, goal = last state.  levels_fn(Z) -> {name: S}."""
    p = f"{H}/l3cache/evaltraj_{env}_l1.pt"
    if not os.path.exists(p): return {}
    ec = Cache(p, "cpu"); tasks = sorted(ec.eps); XYE = None
    pe = os.environ.get("LF_EVAL_H5") or f"{H}/evaltraj_{env}.h5"
    if CFG["h5"] and os.path.exists(pe):
        import h5py; fe = h5py.File(pe, "r"); XYE = fe["xy"][:].astype(np.float64); EOFF = fe["ep_offset"][:]; ELEN = fe["ep_len"][:]
    Zs = [ec.episode(e)[0] for e in tasks]; lens = [len(z) for z in Zs]; L = levels_fn(torch.cat(Zs)); cut = np.cumsum([0] + lens); out = {}
    for name, S in L.items():
        acc = {f"lat_{k}": [] for k in (1, 2, 4, 8)}; acc.update({f"real_{k}": [] for k in (1, 2, 4, 8)}); rf_all, lf_all = [], []
        for i, e in enumerate(tasks):
            s = S[cut[i]: cut[i + 1]]; n = len(s) - 1
            if n < 3: continue
            lat = ((s - s[-1:]).norm(dim=-1) / (s[0] - s[-1]).norm().clamp_min(1e-6)).numpy()
            if XYE is not None:
                fs = int(ELEN[e]) // len(s); x = XYE[int(EOFF[e]) + np.arange(len(s)) * fs]; real = np.linalg.norm(x - x[-1:], axis=1) / max(np.linalg.norm(x[0] - x[-1]), 1e-9)
            else: real = (n - np.arange(n + 1)) / n
            rf_all.append(real); lf_all.append(lat)
            for k in (1, 2, 4, 8):
                if n > k: acc[f"lat_{k}"].append(float(lat[-1 - k])); acc[f"real_{k}"].append(float(real[-1 - k]))
        b = curve(np.concatenate(rf_all), np.concatenate(lf_all), np.linspace(0, 1.2, 13), 1.0, nmin=15)
        out[name] = {"n_trips": len(rf_all), "trip_len_l1_median": float(np.median(lens)) - 1, "binned": {"real_frac": b["r"], "lat_frac": b["C"], "n": b["n"]},
                     "before_goal": {k: (float(np.median(v)) if v else None) for k, v in acc.items()}, "real_is": "xy" if XYE is not None else "steps"}
    return out

out_path = f"{H}/results/diag/levelflat_{env}_{tag}.json"; rep = {"env": env, "near": NEAR, "far": FAR}
# ------------------------------------------------------------------ levels 1 and 2 (plain model) on the level-1 stream
vc = Cache(f"{H}/l3cache/{CFG['cache']}", "cpu"); Z, ep, chunks, xy, typ = collect(vc, CFG["h5"]); rep["typical_xy_move_l1"] = typ
models = {}
for arm in ARMS:
    ck = ckpt(arm)
    if ck is None: print("skip", arm, flush=True); continue
    m = torch.load(ck, map_location="cpu", weights_only=False).eval(); models[arm] = m.get_level(2); print("loaded", arm, "levels", int(getattr(m, "num_levels", 0)), flush=True)
levels = {"L1": (Z, 1)}
for arm, j in models.items(): levels["L2/" + arm] = (enc(j, Z), 2)
rep["main"] = analyse(levels, ep, chunks, xy, typ, 1, CFG["trip"])
rep["expert"] = expert(lambda z: {"L1": z, **{"L2/" + a: enc(j, z) for a, j in models.items()}})
json.dump(rep, open(out_path, "w"), indent=1)
for k, r in rep["main"].items(): print(k, "time r90", r["time_r90"], "rho_time", r["rho_time"], "xy r90", r.get("xy_r90"), "rho_xy", r.get("rho_xy"), flush=True)
for k, r in rep["expert"].items(): print("expert", k, r["before_goal"], flush=True)
# ------------------------------------------------------------------ AntMaze: older 3-level model (authors' level 2, our level 3) on the level-2 stream
if env == "ant" and not os.environ.get("LF_ARMS"):
    try:
        vc2 = Cache(f"{H}/l3cache/val.pt", "cpu"); Z2, ep2, chunks2, xy2, typ2 = collect(vc2, CFG["h5"], maxw=MAXW // 2); lv = {"L2a": (Z2, 1)}
        for arm in ("l3_fixed2", "l3_fixed2_ts43_fd2", "l3_fixed2_ts44_fd2", "l3_rand_uni_fd2"):
            ck = ckpt(arm)
            if ck is None: print("skip", arm, flush=True); continue
            m = torch.load(ck, map_location="cpu", weights_only=False).eval(); print("loaded", arm, "levels", int(getattr(m, "num_levels", 0)), flush=True)
            lv["L3/" + arm] = (enc(m.get_level(3), Z2), 2)
        # xy unit: the level-1 typical move measured above (typ), so real distances are comparable with the main block; unit_steps = 2 level-1 steps per level-2 step
        rep["three_level"] = analyse(lv, ep2, chunks2, xy2, typ * 2, 2, [20, 16]); rep["three_level_typ_check"] = {"l2_step_move": typ2, "l1_step_move": typ}
        for k, r in rep["three_level"].items(): print(k, "time r90", r["time_r90"], "rho_time", r["rho_time"], "xy r90", r.get("xy_r90"), "rho_xy", r.get("rho_xy"), flush=True)
    except Exception as ex:
        import traceback; print("three-level block failed", repr(ex)[:300], traceback.format_exc()[-1500:], flush=True)
json.dump(rep, open(out_path, "w"), indent=1); print("saved", out_path, flush=True)
