"""Dec 16 (droid16): copy of baselines/distance_droid/code/train_droid.py (md5 in SOURCE_MD5.txt) with two additions:
  --extra_val name=path (repeatable): also score the trained head on these never-fitted caches -> meta["val_extra"][name];
  the checkpoint also stores enc_hash (the planner hook prints it; the eval job checks it against the twin).
Original docstring follows.

Dec 13 (distance_droid): train one goal-distance head on DROID level-1 TRAINING latents in one input representation, score it on the
VAL episodes only (never fitted), write <out>.json (+ <out>.pt).

  python train_droid.py --kind {qrl,crl,t2g,podreg,podsig,hilp,l2} --rep {pca16,pca64,full,hist4,nuis1536,l2} --out runs/<rep>/<kind>_s<seed>
kind l2 = no training, the plain Euclidean distance in the representation (the reference).

Equal budget: every trained head gets the same number of updates (--steps) at the same batch (1024 pairs / triples) and its own paper
learning rate (heads.py / train_heads.py DEF; T2G: AdamW 5e-5, wd 1e-3, grad clip 1, margin 1, K_max 23).
Time unit: one DROID level-1 step (0.2 s)."""
import argparse, json, math, os, sys, time
import numpy as np, torch
sys.path.insert(0, "/scratch/js16012/baselines/distance_droid/code")
import heads as HD
import train_heads as TH
import droid_data as DD

H = "/scratch/js16012/hjepa_home/l3cache"
CACHES = {"l1": (f"{H}/droid_l1_train.pt", f"{H}/droid_l1_val.pt"),
          "l2": ("/scratch/js16012/baselines/distance_droid/cache/droid_l2w1_train.pt", "/scratch/js16012/baselines/distance_droid/cache/droid_l2w1_val.pt")}
T2G_CFG = dict(lr=5e-5, wd=1e-3, clip=1.0, kmax=23, head_cfg={})
WINDOWS = {"short": (1, 8), "medium": (9, 32), "long": (33, 128), "all": (1, 10 ** 9)}


def batch_t2g(data, B, kmax, gen):
    """T2G App. A sampler on whole episodes: K = min(K_max, T-1); k ~ U{1..K-2}; gap ~ U{2..K}; k_far = min(k+gap, K); t ~ U{0..T-1-k_far}."""
    dev = data.device; e = torch.multinomial(data.w, B, replacement=True, generator=gen); K = torch.clamp(data.T[e] - 1, max=kmax)
    u = lambda: torch.rand(B, device=dev, generator=gen)
    k = 1 + (u() * (K - 2).float()).long().clamp(max=K - 3)                     # {1..K-2}
    gap = 2 + (u() * (K - 1).float()).long().clamp(max=K - 2)                   # {2..K}
    kf = torch.minimum(k + gap, K); t = (u() * (data.T[e] - kf).float()).long().clamp(max=data.T[e] - 1 - kf)
    return dict(s=data.at(e, t), g_near=data.at(e, t + k), g_far=data.at(e, t + kf), k=k, kf=kf, e=e, t=t)


def spearman(a, b):
    from scipy.stats import spearmanr
    r = spearmanr(a, b).correlation; return float(r) if r == r else float("nan")


def embed_of(head):
    if head is None: return lambda x: x
    if hasattr(head, "embed"): return head.embed
    if hasattr(head, "phi") and hasattr(head, "psi"): return lambda x: head.phi(head.norm(x))
    if hasattr(head, "phi1"): return lambda x: head.phi1(head.norm(x))
    return lambda x: x


@torch.no_grad()
def evaluate(dist, emb, va, goal_stride=4, n_cross=32, chunk=32768, seed=1):
    """Validation episodes only.  For goals g (every goal_stride-th state) and earlier states t < g of the same episode, k = g - t:
    (1) goal-anchored Spearman(d(s_t, g), k) over the states whose k lies in a window, averaged over goals (time-to-goal ranking);
    (2) pairwise Spearman over all (t, g) pairs of an episode with k in the window, averaged over episodes;
    (3) cross-episode AUC: P(d(s_other_episode, g) > d(s_t, g)) for same-episode states with k in the long (33-128) / medium window;
    (4) collapse: CV of d over random val pairs, participation ratio of the head embedding, d(k=1)/d(long)."""
    g0 = torch.Generator().manual_seed(seed); out = {"anch": {w: [] for w in WINDOWS}, "pair": {w: [] for w in WINDOWS}}
    auc_far, auc_med, d1, dlong = [], [], [], []; eps = va.eps_ok.tolist() if hasattr(va, "eps_ok") else range(va.n_eps)
    for i in range(va.n_eps):
        o, T = int(va.off[i]), int(va.T[i]); X = va.z[torch.arange(o, o + T, device=va.device)]
        gs = torch.arange(1, T, goal_stride); tt, gg = [], []
        for g in gs.tolist(): tt.append(torch.arange(g)); gg.append(torch.full((g,), g))
        tt, gg = torch.cat(tt), torch.cat(gg); d = torch.cat([dist(X[tt[c:c + chunk]], X[gg[c:c + chunk]]).float().cpu() for c in range(0, len(tt), chunk)])
        k = (gg - tt)
        # cross-episode states for each goal: n_cross random states of other val episodes
        other = torch.randint(0, va.N, (len(gs) * n_cross * 2,), generator=g0); other = other[(va.e_of.cpu()[other] != int(va.e_of[o].cpu()))][: len(gs) * n_cross]
        reps = len(other) // n_cross; Gc = X[(gs[:reps] - 0).repeat_interleave(n_cross)]
        dc = dist(va.z[other[: reps * n_cross].to(va.device)], Gc).float().cpu().reshape(reps, n_cross)
        for gi, g in enumerate(gs.tolist()):
            m = gg == g; dk, kk = d[m], k[m]
            for w, (lo, hi) in WINDOWS.items():
                sel = (kk >= lo) & (kk <= hi)
                if int(sel.sum()) >= 5: out["anch"][w].append(spearman(dk[sel].numpy(), kk[sel].numpy()))
            if gi < reps:
                for lo, hi, acc in ((33, 128, auc_far), (9, 32, auc_med)):
                    sel = (kk >= lo) & (kk <= hi)
                    if int(sel.sum()) >= 1:
                        a = dc[gi][:, None]; b = dk[sel][None]; acc.append(float(((a > b).float() + 0.5 * (a == b).float()).mean()))
        for w, (lo, hi) in WINDOWS.items():
            sel = (k >= lo) & (k <= hi)
            if int(sel.sum()) >= 10: out["pair"][w].append(spearman(d[sel].numpy(), k[sel].numpy()))
        d1.append(d[k == 1]); dlong.append(d[(k >= 33) & (k <= 128)])
    res = {f"anch_{w}": float(np.nanmean(v)) if v else float("nan") for w, v in out["anch"].items()}
    res.update({f"n_anch_{w}": len(v) for w, v in out["anch"].items()})
    res.update({f"pair_{w}": float(np.nanmean(v)) if v else float("nan") for w, v in out["pair"].items()})
    res["cross_auc_long"] = float(np.mean(auc_far)) if auc_far else float("nan"); res["cross_auc_medium"] = float(np.mean(auc_med)) if auc_med else float("nan")
    d1, dl = torch.cat(d1), torch.cat(dlong); res["d_k1_mean"] = float(d1.mean()); res["d_long_mean"] = float(dl.mean()) if len(dl) else float("nan")
    res["d_k1_over_long"] = res["d_k1_mean"] / max(res["d_long_mean"], 1e-12)
    a, b = va.rand_idx(8192, torch.Generator(device=va.device).manual_seed(seed)), va.rand_idx(8192, torch.Generator(device=va.device).manual_seed(seed + 1))
    dr = dist(va.z[a], va.z[b]).float(); res["d_rand_mean"] = float(dr.mean()); res["d_rand_cv"] = float(dr.std() / dr.mean().clamp_min(1e-12))
    E = torch.cat([emb(va.z[torch.arange(c, min(c + chunk, va.N), device=va.device)]).float() for c in range(0, va.N, chunk)])
    ev = torch.linalg.eigvalsh(torch.cov(E.T).double()).clamp_min(0); res["emb_dim"] = int(E.shape[1]); res["emb_part_ratio"] = float(ev.sum() ** 2 / (ev ** 2).sum())
    res["emb_std_mean"] = float(E.std(0).mean())
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True, choices=list(HD.KINDS) + ["l2"]); ap.add_argument("--rep", required=True, choices=DD.REPS)
    ap.add_argument("--out", required=True); ap.add_argument("--steps", type=int, default=50000); ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--max_minutes", type=float, default=200); ap.add_argument("--seed", type=int, default=42); ap.add_argument("--log_every", type=int, default=2500)
    ap.add_argument("--smoke", action="store_true", help="tiny head, 200 steps, batch 64, 300 train / 8 val episodes")
    ap.add_argument("--train_cache", default=None); ap.add_argument("--val_cache", default=None); ap.add_argument("--extra_val", action="append", default=[])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args(); torch.manual_seed(a.seed); dev = a.device; gen = torch.Generator(device=dev).manual_seed(a.seed)
    if os.path.exists(a.out + ".json") and not a.smoke: print(f"already done: {a.out}.json"); return
    trp, vap = CACHES["l2" if a.rep == "l2" else "l1"]; trp, vap = a.train_cache or trp, a.val_cache or vap
    rep_tf = "full" if a.rep == "l2" else a.rep; t0 = time.time()
    tr = DD.RepData(trp, dev, rep_tf, max_episodes=300 if a.smoke else 0, phase_seed=0)
    va = DD.RepData(vap, dev, rep_tf, tf=tr.tf, max_episodes=8 if a.smoke else 0, phase_seed=7)
    print(f"DATA rep {a.rep} D {tr.D} | train {tr.n_eps} eps {tr.N} states, T max {int(tr.T.max())} | val {va.n_eps} eps {va.N} states | load {time.time() - t0:.0f}s", flush=True)
    extra = {s.split("=", 1)[0]: DD.RepData(s.split("=", 1)[1], dev, rep_tf, tf=tr.tf, max_episodes=8 if a.smoke else 0, phase_seed=11 + i) for i, s in enumerate(a.extra_val)}
    meta = {"enc_hash": tr.enc_hash, "extra_val": a.extra_val, "kind": a.kind, "rep": a.rep, "din": tr.D, "seed": a.seed, "smoke": a.smoke, "train_cache": trp, "val_cache": vap, "time_unit": "DROID level-1 step (0.2 s)"}
    if getattr(tr.tf, "var_share", None) is not None: meta["pca_var_share"] = tr.tf.var_share
    if a.kind == "l2":
        _d = lambda s, g: (s - g).norm(dim=-1); _e = lambda x: x
        val = evaluate(_d, _e, va); meta.update(val=val, val_extra={n: evaluate(_d, _e, v) for n, v in extra.items()})
    else:
        cfg = dict(T2G_CFG if a.kind == "t2g" else TH.DEF[a.kind]); head_cfg = dict(TH.SMOKE_CFG.get(a.kind, dict(width=16, out=8)) if a.smoke else cfg["head_cfg"])
        if a.smoke and a.kind == "t2g": head_cfg = dict(width=16, out=8)
        steps = 200 if a.smoke else a.steps; B = 64 if a.smoke else a.batch; cfg["batch"] = B
        if a.kind == "qrl": head_cfg.setdefault("sp_offset", float(max(15.0, 2.0 * int(tr.T.max()) / tr.K)))
        if a.kind == "podsig": head_cfg.setdefault("scale_target", float(max(15.0, 2.0 * int(tr.T.max()) / tr.K)))
        head = HD.build_head(a.kind, tr.D, head_cfg).to(dev)
        zf = tr.z[torch.randperm(tr.N, generator=torch.Generator().manual_seed(0))[:200000].to(dev)]; head.mu.copy_(zf.mean(0)); head.sd.copy_(zf.std(0) + 1e-6); del zf
        if a.kind in ("qrl", "podsig"):
            opt = torch.optim.Adam([{"params": head.critic_params(), "lr": cfg["lr"]}, {"params": [head.raw_lagrange], "lr": cfg["lr_lagrange"]}])
        elif a.kind == "hilp": opt = torch.optim.Adam(head.critic_params(), lr=cfg["lr"])
        elif a.kind == "t2g": opt = torch.optim.AdamW(head.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
        else: opt = torch.optim.Adam(head.parameters(), lr=cfg["lr"])
        print(f"HEAD {a.kind} cfg {head_cfg} train_cfg { {k: v for k, v in cfg.items() if k != 'head_cfg'} } steps {steps}", flush=True)
        hist = []; t1 = time.time(); done = 0
        for it in range(1, steps + 1):
            b = batch_t2g(tr, B, cfg["kmax"], gen) if a.kind == "t2g" else TH.batch_for(a.kind, tr, B, cfg, gen)
            loss, info = head.loss(**b); opt.zero_grad(set_to_none=True); loss.backward()
            if a.kind == "t2g": torch.nn.utils.clip_grad_norm_(head.parameters(), cfg["clip"])
            opt.step(); done = it
            if a.kind == "hilp": head.update_target()
            if not math.isfinite(float(loss)): print(f"NONFINITE loss at step {it}", flush=True); break
            if it % (50 if a.smoke else a.log_every) == 0 or it == steps:
                el = time.time() - t1; info.update(step=it, it_per_s=it / el); hist.append(info)
                print("STEP " + json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in info.items()}), flush=True)
                if el > 60 * a.max_minutes: print(f"time cap at step {it}", flush=True); break
        head.eval(); train_s = time.time() - t1
        val = evaluate(head.distance, embed_of(head), va); meta.update(val_extra={n: evaluate(head.distance, embed_of(head), v) for n, v in extra.items()})
        meta.update(head_cfg=head_cfg, train_cfg={k: v for k, v in cfg.items() if k != "head_cfg"}, steps_done=done, steps_planned=steps, train_seconds=train_s,
                    params=int(sum(p.numel() for n, p in head.named_parameters() if not n.startswith("t_phi"))), history=hist, val=val,
                    gpu=torch.cuda.get_device_name(0) if dev.startswith("cuda") else "cpu")
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        torch.save(dict(meta, state_dict={k: v.cpu() for k, v in head.state_dict().items()}), a.out + ".pt")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(meta, open(a.out + ".json.tmp", "w"), indent=1); os.replace(a.out + ".json.tmp", a.out + ".json")
    print(f"VAL {a.kind} {a.rep} " + json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in meta["val"].items()}), flush=True)
    for n, v in meta.get("val_extra", {}).items(): print(f"VALX {n} {a.kind} {a.rep} " + json.dumps({k: (round(x, 4) if isinstance(x, float) else x) for k, x in v.items()}), flush=True)
    print(f"DONE {a.out} total {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
