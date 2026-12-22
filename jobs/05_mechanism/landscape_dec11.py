"""Dec 11: is the length-loss gain in the planning landscape?  Pre-registration: landscape_prediction_dec11.md.  CPU only, nothing trained.
Search = the level-2 planner of <env>_l2_seg as in diag_lenmech_k.py (stored-set mean + 1 queue-std noise, 2-98% clip box, AdamW 0.1, length input 2).
usage: landscape_dec11.py ENV [ARM ...]   (default: plain + length loss, 3 training seeds)   LS_QUICK=1 smoke  ->  landscape_dec11_<env>.json"""
import json, os, sys, time, numpy as np, torch
sys.path.insert(0, "/scratch/js16012/H-JEPA_official/h_jepa")
from train_l3 import Cache, table_items
from segmentation import BoundaryTable
from models.jepa import segment_states_and_actions
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 16)))
H = os.environ["HJEPA_HOME"]; env = sys.argv[1]; QUICK = os.environ.get("LS_QUICK") == "1"
PRE = {"ant": "", "fourroom": "fourroom_", "pusht": "pusht_", "cube": "cube_"}
L1C = {"ant": "l1_val.pt", "fourroom": "fourroom_l1_val.pt", "pusht": "pusht_l1_train.pt", "cube": "cube_l1_val.pt"}
arms = sys.argv[2:] or [PRE[env] + a + s for a in ("l2o_fixed2", "l2o_rand_uni") for s in ("", "_ts43", "_ts44")]
if QUICK: arms = arms[:1] + arms[3:4]
S = 8 if QUICK else 32; STEPS = 30 if QUICK else 90; LR = 0.1; MIN_ITS, PATIENCE, REL = 30, 5, 1e-2
KT = {"ant": 9, "fourroom": 12, "pusht": 8, "cube": 2}[env]; NVAL = 10 if QUICK else 150; NTASK = 4 if QUICK else 50; NPOOL = 3000 if QUICK else 20000; MC = 64; CHP = 25
out = f"/scratch/js16012/tmp/bypass/landscape_dec11_{env}{'_quick' if QUICK else ''}.json"; rep = json.load(open(out)) if os.path.exists(out) else {}
nrm = lambda x: x.norm(dim=-1)
def stop_point(best):
    n = best.shape[1]; ref = torch.full((n,), float("inf")); stalled = torch.zeros(n, dtype=torch.long); stop = torch.full((n,), best.shape[0], dtype=torch.long); done = torch.zeros(n, dtype=torch.bool)
    for t in range(best.shape[0]):
        imp = ((ref - best[t]) > REL * ref.abs().clamp_min(1e-12)) | ~torch.isfinite(ref)
        ref = torch.where(imp & ~done, best[t], ref); stalled = torch.where(imp, torch.zeros_like(stalled), stalled + 1)
        s_ = (~done) & (t + 1 >= MIN_ITS) & (stalled >= PATIENCE); stop[s_] = t + 1; done |= s_
    return stop
def spearman(x, y):
    rx, ry = x.argsort().argsort().float(), y.argsort().argsort().float(); rx, ry = rx - rx.mean(), ry - ry.mean(); return float((rx * ry).sum() / (rx.norm() * ry.norm()).clamp_min(1e-9))
# ---------------------------------------------------------------- model-independent windows (same for every model of the env)
vc = Cache(f"{H}/l3cache/{L1C[env]}", "cpu"); offs = sorted((o, e) for e, o in vc.off.items()); OFFA = np.array([o for o, _ in offs]); EPA = np.array([e for _, e in offs])
ep_of = lambda flat: EPA[np.searchsorted(OFFA, np.asarray(flat), side="right") - 1]
vt = BoundaryTable.fixed({e: vc.T2[e] for e in vc.eps}, 2); vst, vlen = table_items(vt, vc, 1 + 2 * KT, n_segments=KT)
vi = torch.randperm(vst.numel(), generator=torch.Generator().manual_seed(0))[:NVAL]; vst, vlen = vst[vi], vlen[vi]; vEmb, vAct = vc.span(vst, 1 + 2 * KT); vep = ep_of(vst.numpy())
it = [(e, k) for e in vc.eps for k in range(0, vc.T2[e] - 2)]; rng = np.random.default_rng(0); it = [it[i] for i in sorted(rng.choice(len(it), min(NPOOL, len(it)), replace=False))]
pst = torch.as_tensor([vc.off[e] + k for e, k in it]); pep = np.array([e for e, _ in it]); pE3, pA3 = vc.span(pst, 3)
ec = Cache(f"{H}/l3cache/evaltraj_{env}_l1.pt", "cpu"); tasks = sorted(ec.eps)[:NTASK]
src = np.array(["task"] * len(tasks) + ["val"] * NVAL); pair_ep = np.concatenate([np.full(len(tasks), -1), vep])
print(env, "pairs", len(src), "pool", len(pst), "arms", arms, flush=True)
for arm in arms:
    if arm in rep and rep[arm].get("complete"): print("skip done", arm); continue
    ck = f"{H}/ckpts/{env}/{arm}/seed42/{arm}_object.ckpt"
    if not os.path.exists(ck): print("skip (no ckpt)", arm, flush=True); continue
    t0 = time.time(); m = torch.load(ck, map_location="cpu", weights_only=False).eval(); j = m.get_level(2); d_max = int(j.seg_d_max); fact = bool(getattr(j, "factored", False))
    for p in m.parameters(): p.requires_grad_(False)
    de2 = j.dur_embed(torch.full((1, 1, 1), 2.0 / d_max)).float()
    def step1(hh, zz):
        e_ = j.predict(hh[:, None], j.action_embed(zz[:, None]).float() + de2)[:, 0]
        return e_ if not fact else j.factored_combine(hh[:, None], zz[:, None], torch.full((hh.shape[0], 1), 2.0), e_[:, None])[:, 0]
    def rollout(h_, a_):
        hs, cur = [], h_
        for k in range(a_.shape[1]): cur = step1(cur, a_[:, k]); hs.append(cur)
        return torch.stack(hs, 1)
    with torch.no_grad():
        h0s, gs = [], []
        for e in tasks:                                                           # goal = task goal frame, as in diag_lenmech_k.py
            T = ec.T2[e]; n = (T - 1) // 2; em, ac = ec.episode(e); sl = [2] * n + ([1] if (env in ("pusht", "cube") and (T - 1) % 2) else []); LE = sum(sl) + 1
            h, _, _ = segment_states_and_actions(j, em[None, :LE], ac[None, :LE], torch.tensor([sl], dtype=torch.long), d_max); h0s.append(h[0, 0].float()); gs.append(h[0, -1].float())
        hv, _, aV = segment_states_and_actions(j, vEmb, vAct, vlen, d_max); hv = hv.float()
        h0 = torch.cat([torch.stack(h0s), hv[:, 0]]); g_ = torch.cat([torch.stack(gs), hv[:, KT]]); d0 = ((h0 - g_) ** 2).sum(-1).clamp_min(1e-9); NP = len(h0)
        ph, _, plat = segment_states_and_actions(j, pE3, pA3, torch.full((len(pst), 1), 2, dtype=torch.long), d_max); PS, PE, PZ = ph[:, 0].float(), ph[:, 1].float(), plat[:, 0].float()
        A = PZ.shape[-1]; st = float(nrm(PE - PS).median())
        q = getattr(j, "latent_action_queue", None); q = q.detach().float().reshape(-1, A) if (torch.is_tensor(q) and q.numel() > 0) else PZ
        qm, qs, lo, hi = q.mean(0), q.std(0, unbiased=False).clamp_min(1e-4), torch.quantile(q, 0.02, dim=0), torch.quantile(q, 0.98, dim=0)
        # ------------------------------------------------ (4b) fidelity on real candidates
        PPown = torch.cat([step1(PS[c:c + 4000], PZ[c:c + 4000]) for c in range(0, len(PS), 4000)])
        g0 = torch.Generator().manual_seed(0); r1, r2 = torch.randint(0, len(PS), (2, 200000), generator=g0); sq = float(nrm(PS[r1] - PS[r2]).quantile(0.10))
        fid, fid_own, ncand, imp_real = [], [], [], []
        for i in range(NP):
            D = nrm(PS - h0[i]); D[torch.as_tensor(pep == pair_ep[i])] = float("inf"); ok = torch.nonzero(D < sq)[:, 0]
            if len(ok) < 8: fid.append(np.nan); fid_own.append(np.nan); ncand.append(len(ok)); continue
            ok = ok[D[ok].argsort()[:MC]]; ncand.append(len(ok))
            mc = ((step1(h0[i].expand(len(ok), -1), PZ[ok]) - g_[i]) ** 2).sum(-1) / d0[i]; rc = ((PE[ok] - g_[i]) ** 2).sum(-1) / d0[i]; oc = ((PPown[ok] - g_[i]) ** 2).sum(-1) / d0[i]
            fid.append(spearman(mc, rc)); fid_own.append(spearman(oc, rc)); imp_real.append(float((rc < ((PS[ok] - g_[i]) ** 2).sum(-1) / d0[i]).float().mean()))
    # ---------------------------------------------------- search, in chunks of pairs
    per = {k: [] for k in ("best_stop", "best_end", "near_best", "spread", "drop5", "drop1", "drop03", "cos_best", "cos_own", "first_closer", "first_rel", "grad_rel", "stop_it", "arrive", "found_step")}
    for c0 in range(0, NP, CHP):
        sl_ = slice(c0, min(NP, c0 + CHP)); nb = sl_.stop - sl_.start; hh, gg, dd = h0[sl_].repeat_interleave(S, 0), g_[sl_].repeat_interleave(S, 0), d0[sl_].repeat_interleave(S, 0)
        gen = torch.Generator().manual_seed(1000 + c0); noise = torch.randn(nb, S, KT, A, generator=gen) * qs; noise[:, 0] = 0
        a = (qm.view(1, 1, 1, -1) + noise).clamp(lo, hi).reshape(nb * S, KT, A).requires_grad_(True); a_init = a.detach().clone(); opt = torch.optim.AdamW([a], lr=LR)
        C = torch.zeros(STEPS + 1, nb * S); F = torch.zeros(STEPS + 1, nb * S); MV = torch.zeros(STEPS + 1, nb * S)
        for t in range(STEPS + 1):
            W = rollout(hh, a); cp = ((W[:, -1] - gg) ** 2).sum(-1) / dd
            opt.zero_grad(); cp.sum().backward()
            with torch.no_grad():
                C[t] = cp.detach(); F[t] = ((W[:, 0] - gg) ** 2).sum(-1).detach() / dd; MV[t] = (nrm(torch.cat([hh[:, None], W.detach()], 1).diff(dim=1)) / st).mean(1)
            if t == 0:
                G0 = (a.grad * qs).detach().clone()                                    # gradient in whitened coordinates
                with torch.no_grad():
                    dirn = G0 / G0.flatten(1).norm(dim=1)[:, None, None].clamp_min(1e-12) * (KT * A) ** 0.5
                    c2 = ((rollout(hh, (a - 0.3 * dirn * qs).clamp(lo, hi))[:, -1] - gg) ** 2).sum(-1) / dd; drop03 = ((cp.detach() - c2) / cp.detach()).view(nb, S)
                    grad_rel = (G0.flatten(1).norm(dim=1) / cp.detach()).view(nb, S)
            if t == STEPS: a_end = a.detach().clone(); break
            opt.step()
            with torch.no_grad(): a.copy_(torch.minimum(torch.maximum(a, lo), hi))
        Cv, Fv, MVv = C.view(STEPS + 1, nb, S), F.view(STEPS + 1, nb, S), MV.view(STEPS + 1, nb, S); ar = torch.arange(nb)
        bt = Cv.min(2).values; bi = Cv.argmin(2); stop = stop_point(bt[:STEPS]); si = (stop - 1).clamp(0, STEPS - 1)
        bstop = bt[si, ar]; bidx = bi[si, ar]; end = Cv[STEPS]; bend = end.min(1).values; ibest = end.argmin(1)
        near = (end <= 1.1 * bend[:, None] + 1e-3).float().mean(1); spread = end.median(1).values - bend
        d5 = 1 - (Cv[5] / Cv[0]).clamp_min(1e-12) ** (1 / 5); d1 = 1 - Cv[1] / Cv[0]
        aw0, awe = (a_init / qs).view(nb, S, -1), (a_end / qs).view(nb, S, -1); G = -G0.view(nb, S, -1)
        dbest = awe[ar, ibest][:, None] - aw0; down = awe - aw0
        cosf = lambda u, v: (u * v).sum(-1) / (u.norm(dim=-1) * v.norm(dim=-1)).clamp_min(1e-12)
        cb = cosf(G, dbest); cb[ar, ibest] = float("nan"); cb[dbest.norm(dim=-1) < 1e-6] = float("nan"); co = cosf(G, down); co[down.norm(dim=-1) < 1e-6] = float("nan")
        fc = Fv[si, ar, bidx]
        per["best_stop"] += bstop.tolist(); per["best_end"] += bend.tolist(); per["near_best"] += near.tolist(); per["spread"] += spread.tolist()
        per["drop5"] += d5.median(1).values.tolist(); per["drop1"] += d1.median(1).values.tolist(); per["drop03"] += drop03.median(1).values.tolist()
        per["cos_best"] += cb.nanmedian(1).values.tolist(); per["cos_own"] += co.nanmedian(1).values.tolist(); per["first_closer"] += (fc < 1).float().tolist(); per["first_rel"] += fc.tolist()
        per["grad_rel"] += grad_rel.median(1).values.tolist(); per["stop_it"] += stop.float().tolist(); per["arrive"] += (bstop.sqrt() < 0.3).float().tolist(); per["found_step"] += MVv[si, ar, bidx].tolist()
        print(f"  {arm} pairs {sl_.stop}/{NP} {time.time() - t0:.0f}s", flush=True)
    per["fidelity"] = fid; per["fidelity_own"] = fid_own; per["n_cand"] = ncand
    summ = {}
    for nm, msk in (("all", np.ones(NP, bool)), ("task", src == "task"), ("val", src == "val")):
        summ[nm] = {k: float(np.nanmedian(np.asarray(v, float)[msk])) if np.isfinite(np.asarray(v, float)[msk]).any() else None for k, v in per.items()}
        summ[nm]["fidelity_n"] = int(np.isfinite(np.asarray(fid, float)[msk]).sum())
    rep[arm] = {"env": env, "kind": "plain" if "fixed2" in arm else "lenloss", "KT": KT, "S": S, "steps": STEPS, "A": int(A), "step_true": st, "s_thr": sq, "n_pairs": NP,
                "real_improve_share": float(np.mean(imp_real)) if imp_real else None, "summary": summ, "per_pair": per, "secs": time.time() - t0, "complete": True}
    json.dump(rep, open(out, "w")); print(arm, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in summ["all"].items()}), f"{time.time() - t0:.0f}s", flush=True)
print("done", flush=True)
