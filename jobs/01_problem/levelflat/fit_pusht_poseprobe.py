"""Dec 17: pose read-outs for the Push-T causal test of the staged-progress account (copy of h_jepa/fit_posprobe.py; CPU only).
Ridge map (lambda 10, standardised level-2 boundary states at length 2, as the planner sees them) to targets in TOLERANCE units:
  block:  [block x / 20, block y / 20, cos(angle) / c, sin(angle) / c],  c = 2 sin(10 deg): a 20-degree turn is a chord of 1
  all:    block + [pusher x / 20, pusher y / 20]
Fitted on TRAINING episodes only (80% fit, 20% report R2); validation only scored; evaluation trips not touched.
Saves ckpts/pusht/<arm>/seed42/pose_probe_{block,all}.pt = {W, mu, sd, r2 per target, ...} (keys W, mu, sd as the POSCOST hook reads).
Usage: fit_pusht_poseprobe.py <arm> [<arm> ...]"""
import os, sys, numpy as np, torch, h5py
sys.path.insert(0, "/scratch/js16012/H-JEPA_official/h_jepa")
from train_l3 import Cache, segment_states_and_actions
H = os.environ["HJEPA_HOME"]; env, arms = "pusht", sys.argv[1:]; torch.manual_seed(0); NSEG = 4; C = 2 * np.sin(np.radians(10))
SRC = (("pusht_l1_train.pt", "pusht_expert_train.h5"), ("pusht_l1_val.pt", "pusht_expert_val.h5"))
def targets(s):
    return np.stack([s[..., 2] / 20, s[..., 3] / 20, np.cos(s[..., 4]) / C, np.sin(s[..., 4]) / C, s[..., 0] / 20, s[..., 1] / 20], -1).astype(np.float32)
def windows(cache_name, h5_name, n_cap, seed):
    vc = Cache(f"{H}/l3cache/{cache_name}", "cpu"); f = h5py.File(f"{H}/{h5_name}", "r"); ST = f["state"]; OFF = f["ep_offset"][:]; LEN = f["ep_len"][:]
    assert max(vc.eps) < len(LEN), (cache_name, h5_name, max(vc.eps), len(LEN))
    rng = np.random.default_rng(seed); eps = [e for e in vc.eps if vc.T2[e] >= 2 * NSEG + 2]; rng.shuffle(eps); eps = eps[: min(len(eps), 4000)]
    it = []
    for e in eps:
        fs = LEN[e] // vc.T2[e]; assert fs >= 1 and abs(LEN[e] / vc.T2[e] - fs) < 1.0, (e, LEN[e], vc.T2[e])
        ks = np.arange(0, vc.T2[e] - (2 * NSEG + 2) + 1, 2)
        for k in rng.choice(ks, min(2, len(ks)), replace=False): it.append((e, int(k), int(fs)))
    rng.shuffle(it); it = it[:n_cap]
    y = torch.stack([torch.as_tensor(targets(ST[np.sort(OFF[e] + (k + 2 * np.arange(NSEG + 1)) * fs)][:, :5].astype(np.float64))) for e, k, fs in it])
    st = torch.as_tensor([vc.off[e] + k for e, k, _ in it], dtype=torch.long); ep = torch.as_tensor([e for e, _, _ in it])
    return vc, st, y, ep
tr = windows(*SRC[0], 8000, 0); va = windows(*SRC[1], 1500, 1); print("windows train", len(tr[1]), "val", len(va[1]), flush=True)
NAMES = ["block_x", "block_y", "cos", "sin", "pusher_x", "pusher_y"]
for arm in arms:
    ck = f"{H}/ckpts/{env}/{arm}/seed42/{arm}_object.ckpt"
    if not os.path.exists(ck): print("skip", arm, flush=True); continue
    j = torch.load(ck, map_location="cpu", weights_only=False).eval().get_level(2); d_max = int(j.seg_d_max)
    def states(vc, st):
        hs = []
        with torch.no_grad():
            for c in range(0, len(st), 500):
                e2, a2 = vc.span(st[c:c + 500], 2 * NSEG + 2); h, _, _ = segment_states_and_actions(j, e2, a2, torch.full((e2.shape[0], NSEG), 2, dtype=torch.long), d_max); hs.append(h.float())
        return torch.cat(hs)
    hT = states(tr[0], tr[1]); hV = states(va[0], va[1]); D = hT.shape[-1]
    ueps = torch.unique(tr[3]); g = torch.Generator().manual_seed(0); hold = set(ueps[torch.randperm(len(ueps), generator=g)[: len(ueps) // 5]].tolist())
    fit = torch.tensor([int(e) not in hold for e in tr[3].tolist()])
    X = hT[fit].reshape(-1, D); mu, sd = X.mean(0), X.std(0) + 1e-6; Xs = torch.cat([(X - mu) / sd, torch.ones(len(X), 1)], 1)
    for name, cols in (("block", [0, 1, 2, 3]), ("all", [0, 1, 2, 3, 4, 5])):
        Y = tr[2][fit][..., cols].reshape(-1, len(cols)); W = torch.linalg.solve(Xs.T @ Xs + 10.0 * torch.eye(D + 1), Xs.T @ Y)
        pos = lambda h: torch.cat([(h - mu) / sd, torch.ones(*h.shape[:-1], 1)], -1) @ W
        def r2(P, T_):
            P, T_ = P.reshape(-1, len(cols)), T_.reshape(-1, len(cols)); return [float(1 - ((P[:, i] - T_[:, i]) ** 2).sum() / ((T_[:, i] - T_[:, i].mean()) ** 2).sum()) for i in range(len(cols))]
        PV = pos(hV); TV = va[2][..., cols]
        # does the read-out distance to the window's last state track the true distance? (validation windows)
        dro = ((PV - PV[:, -1:]) ** 2).sum(-1)[:, :-1].reshape(-1).numpy(); dtr = ((TV - TV[:, -1:]) ** 2).sum(-1)[:, :-1].reshape(-1).numpy()
        rk = lambda x: np.argsort(np.argsort(x)); rho = float(np.corrcoef(rk(dro), rk(dtr))[0, 1])
        out = {"W": W, "mu": mu, "sd": sd, "targets": [NAMES[i] for i in cols], "r2_train_holdout": r2(pos(hT[~fit]), tr[2][~fit][..., cols]), "r2_val": r2(PV, TV),
               "val_spearman_readout_vs_true_goal_distance": rho, "n_fit": int(len(X)), "env": env, "arm": arm, "fitted_on": SRC[0]}
        p = f"{H}/ckpts/{env}/{arm}/seed42/pose_probe_{name}.pt"; torch.save(out, p)
        print("saved", p, "| r2 train-holdout", [round(v, 3) for v in out["r2_train_holdout"]], "| r2 val", [round(v, 3) for v in out["r2_val"]], "| val rho(read-out goal distance, true)", round(rho, 3), "| n_fit", out["n_fit"], flush=True)
print("done", flush=True)
