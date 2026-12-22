"""Dec 17: WHAT does the planner's search change in the plan's end state, part by part?  CPU, nothing trained.
Search copied from bypass/diag_lenmech_k.py (unchanged).  Prediction: bypass/planparts_prediction_dec17.md
usage: diag_planparts.py ENV TAG ARM [ARM ...]"""
import json, os, sys, numpy as np, torch
sys.path.insert(0, "/scratch/js16012/H-JEPA_official/h_jepa")
from train_l3 import Cache
from models.jepa import segment_states_and_actions
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 8)))
H = os.environ["HJEPA_HOME"]; env, tag, arms = sys.argv[1], sys.argv[2], sys.argv[3:]; torch.manual_seed(0)
S, STEPS, LR = 32, 90, 0.1; MIN_ITS, PATIENCE, REL = 30, 5, 1e-2; KT = {"ant": 9, "fourroom": 12, "pusht": 8, "cube": 2}[env]; ITS = [0, 5, 10, 20, 30, 45, 60, 89]
C = 2 * np.sin(np.radians(10))
PARTS = {"pusht": {"block_px": (slice(0, 2), lambda d: 20 * d.norm(dim=-1)), "angle_deg": (slice(2, 4), lambda d: torch.rad2deg(2 * torch.asin((C * d.norm(dim=-1) / 2).clamp(max=1)))), "pusher_px": (slice(4, 6), lambda d: 20 * d.norm(dim=-1))}}.get(env, {"xy": (slice(0, 2), lambda d: d.norm(dim=-1))})
PROBE = "pose_probe_all.pt" if env == "pusht" else "pos_probe.pt"
out = f"{H}/results/diag/planparts_{env}_{tag}.json"; rep = json.load(open(out)) if os.path.exists(out) else {}
md = lambda v: float(torch.as_tensor(v).float().nanmedian()); nrm = lambda x: x.norm(dim=-1)
def stop_point(best):
    n = best.shape[1]; ref = torch.full((n,), float("inf")); stalled = torch.zeros(n, dtype=torch.long); stop = torch.full((n,), best.shape[0], dtype=torch.long); done = torch.zeros(n, dtype=torch.bool)
    for t in range(best.shape[0]):
        imp = ((ref - best[t]) > REL * ref.abs().clamp_min(1e-12)) | ~torch.isfinite(ref)
        ref = torch.where(imp & ~done, best[t], ref); stalled = torch.where(imp, torch.zeros_like(stalled), stalled + 1)
        s_ = (~done) & (t + 1 >= MIN_ITS) & (stalled >= PATIENCE); stop[s_] = t + 1; done |= s_
    return stop
for arm in arms:
    if arm in rep: continue
    ck = f"{H}/ckpts/{env}/{arm}/seed42/{arm}_object.ckpt"; pp = f"{H}/ckpts/{env}/{arm}/seed42/{PROBE}"
    if not (os.path.exists(ck) and os.path.exists(pp)): print("skip", arm, os.path.exists(ck), os.path.exists(pp), flush=True); continue
    m = torch.load(ck, map_location="cpu", weights_only=False).eval(); j = m.get_level(2); d_max = int(j.seg_d_max); fact = bool(getattr(j, "factored", False))
    for p in m.parameters(): p.requires_grad_(False)
    P = torch.load(pp, map_location="cpu", weights_only=False); Wp, mu, sd = [torch.as_tensor(P[k]).float() for k in ("W", "mu", "sd")]
    ro = lambda h: torch.cat([(h.float() - mu) / sd, torch.ones(*h.shape[:-1], 1)], -1) @ Wp
    de2 = j.dur_embed(torch.full((1, 1, 1), 2.0 / d_max)).float()
    def rollout(h_, a_):
        hs, cur = [], h_
        for k in range(a_.shape[1]):
            e_ = j.predict(cur[:, None], j.action_embed(a_[:, k][:, None]).float() + de2)[:, 0]
            cur = e_ if not fact else j.factored_combine(cur[:, None], a_[:, k][:, None], torch.full((cur.shape[0], 1), 2.0), e_[:, None])[:, 0]
            hs.append(cur)
        return torch.stack(hs, 1)
    q = getattr(j, "latent_action_queue", None); assert torch.is_tensor(q) and q.numel() > 0, "no stored latent actions"; A = q.shape[-1]; q = q.detach().float().reshape(-1, A)
    qm, qs, lo, hi = q.mean(0), q.std(0, unbiased=False).clamp_min(1e-4), torch.quantile(q, 0.02, dim=0), torch.quantile(q, 0.98, dim=0)
    ec = Cache(f"{H}/l3cache/evaltraj_{env}_l1.pt", "cpu"); tasks = sorted(ec.eps); h0s, gs = [], []
    for e in tasks:
        T = ec.T2[e]; n = (T - 1) // 2; em, ac = ec.episode(e)
        with torch.no_grad(): h, _, _ = segment_states_and_actions(j, em[None, : 2 * n + 1], ac[None, : 2 * n + 1], torch.full((1, n), 2, dtype=torch.long), d_max)
        h0s.append(h[0, 0].float()); gs.append(h[0, -1].float())
    h0, g_ = torch.stack(h0s), torch.stack(gs); nb = h0.shape[0]; d0 = ((h0 - g_) ** 2).sum(-1).clamp_min(1e-9); hh, gg, dd = h0.repeat_interleave(S, 0), g_.repeat_interleave(S, 0), d0.repeat_interleave(S, 0)
    R0, RG = ro(h0), ro(g_); start = {k: f(R0[:, sl] - RG[:, sl]) for k, (sl, f) in PARTS.items()}
    r = {"env": env, "n_tasks": nb, "start_readout_median": {k: md(v) for k, v in start.items()}}
    gen = torch.Generator().manual_seed(1000); noise = torch.randn(nb, S, KT, A, generator=gen) * qs; noise[:, 0] = 0
    a = (qm.view(1, 1, 1, -1) + noise).clamp(lo, hi).reshape(nb * S, KT, A).requires_grad_(True); opt = torch.optim.AdamW([a], lr=LR); best = torch.zeros(STEPS, nb); snaps = {}
    for step in range(STEPS):
        W = rollout(hh, a); cp = ((W[:, -1] - gg) ** 2).sum(-1) / dd; opt.zero_grad(); cp.sum().backward(); bi = cp.detach().view(nb, S).argmin(1); best[step] = cp.detach().view(nb, S)[torch.arange(nb), bi]
        if step in ITS: snaps[step] = W.detach().view(nb, S, KT, -1)[torch.arange(nb), bi].clone()            # best plan's imagined states (nb, KT, D)
        opt.step()
        with torch.no_grad(): a.copy_(torch.minimum(torch.maximum(a, lo), hi))
    stop = stop_point(best); r["stop_it_median"] = md(stop.float()); r["by_iteration"] = {}
    for t in ITS:
        E = ro(snaps[t][:, -1]); row = {"cost_left": md(best[t].sqrt())}
        for k, (sl, f) in PARTS.items():
            ok = start[k] > 0.25 * start[k].median(); row[k + "_left"] = md(f(E[:, sl] - RG[:, sl])[ok] / start[k][ok])
        r["by_iteration"][str(t)] = row
    Tj = ro(snaps[ITS[-1]]); r["final_plan_by_imagined_step"] = {}
    for k, (sl, f) in PARTS.items():
        ok = start[k] > 0.25 * start[k].median(); r["final_plan_by_imagined_step"][k + "_left"] = [md(f(Tj[:, i, sl] - RG[:, sl])[ok] / start[k][ok]) for i in range(KT)]
    r["final_plan_by_imagined_step"]["cost_left"] = [md((((snaps[ITS[-1]][:, i] - g_) ** 2).sum(-1) / d0).sqrt()) for i in range(KT)]
    if env == "pusht":                                                                                       # read-out check against the true start and goal states (read-only)
        import h5py; f5 = h5py.File(f"{H}/evaltraj_pusht.h5", "r"); ST = f5["state"][:, :5].astype(np.float64); OFF = f5["ep_offset"][:]; LEN = f5["ep_len"][:]; err = {"block_px": [], "angle_deg": [], "pusher_px": []}
        for i, e in enumerate(tasks):
            T = ec.T2[e]; fs = int(LEN[e]) // T; n = (T - 1) // 2
            for hrow, fr in ((R0[i], 0), (RG[i], 2 * n * fs)):
                s = ST[OFF[e] + fr]; err["block_px"].append(float(np.linalg.norm(20 * hrow[0:2].numpy() - s[2:4]))); err["pusher_px"].append(float(np.linalg.norm(20 * hrow[4:6].numpy() - s[0:2])))
                th = np.arctan2(float(hrow[3]), float(hrow[2])); dth = abs((th - s[4] + np.pi) % (2 * np.pi) - np.pi); err["angle_deg"].append(float(np.degrees(dth)))
        r["readout_error_median_on_task_states"] = {k: float(np.median(v)) for k, v in err.items()}
    rep[arm] = r; json.dump(rep, open(out, "w"), indent=1); print(arm, json.dumps({k: v for k, v in r.items() if k != "final_plan_by_imagined_step"})[:1500], flush=True)
print("done", flush=True)
