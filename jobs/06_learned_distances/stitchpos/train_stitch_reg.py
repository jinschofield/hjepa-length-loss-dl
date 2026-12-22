"""Dec 17: stitched positives with a non-contrastive regulariser in place of negatives. podsig's head and constrained form
(baselines/distance heads.PODSigHead): minimise w * REG(embedding) subject to E[relu(d(x, y) - target)^2] <= eps^2 (Lagrange multiplier
as QRL / podsig), d = dscale * IQE.  Pairs: within-episode positives (target k) mixed 50/50 with stitched positives (target k1+k2+1);
--pairs omitted = within-episode only.  REG on the 2048-d IQE input embedding of all pair starts and ends:
  sig : SIGReg (Epps-Pulley sketch, heads.sigreg_stat = H-JEPA h_jepa/loss.py SIGReg without DDP; 17 knots, 1024 slices), as podsig.
  vic : VICReg variance + covariance (Bardes et al. 2022): 25 * mean_j relu(1 - sqrt(Var_j + 1e-4)) + 1 * sum_{i != j} Cov_ij^2 / D.
No negatives, no push-apart on pairs.  Checkpoint kind 'podsig' (planner hook loads it unchanged).  Resumes from <out>.resume."""
import argparse, json, os, sys, time
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, "/scratch/js16012/baselines/distance"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import heads as HD, train_heads as TH
from train_stitch import batch_st


def vicreg(e, mu_c=25.0, nu_c=1.0):
    e = e.float(); e = e - e.mean(0); std = torch.sqrt(e.var(0) + 1e-4); var = F.relu(1 - std).mean()
    c = (e.T @ e) / (e.shape[0] - 1); cov = (c.square().sum() - c.diagonal().square().sum()) / e.shape[1]
    return mu_c * var + nu_c * cov, float(var), float(cov), float(std.mean())


def svreg(e, n_dir=1024):
    """SVReg, sliced variance regularisation (Ren et al., arXiv 2611.35007, Eq. 1): E_u[max(0, 1 - std_t(z_t . u))^2], u uniform on the
    unit sphere, std over the batch. Fresh directions every step."""
    u = torch.randn(e.shape[1], n_dir, device=e.device); u = u / u.norm(dim=0, keepdim=True); std = (e.float() @ u).std(0)
    return F.relu(1 - std).square().mean(), float(std.mean()), float(std.min())


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--cache", required=True); ap.add_argument("--val_cache", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--reg", required=True, choices=["sig", "vic", "sv"]); ap.add_argument("--w", type=float, default=1.0); ap.add_argument("--pairs", default=None); ap.add_argument("--thr", default=None)
    ap.add_argument("--p_st", type=float, default=0.5); ap.add_argument("--nb_cost", type=float, default=1.0); ap.add_argument("--steps", type=int, default=300000); ap.add_argument("--max_minutes", type=float, default=400)
    ap.add_argument("--seed", type=int, default=42); ap.add_argument("--pow", type=float, default=2.0); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--log_every", type=int, default=5000)
    ap.add_argument("--ckpt_every", type=int, default=10000); ap.add_argument("--variant", default=""); ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args(); torch.manual_seed(a.seed); dev = a.device; gen = torch.Generator(device=dev).manual_seed(a.seed)
    cfg = dict(TH.DEF["podsig"]); head_cfg = dict(TH.SMOKE_CFG["podsig"] if a.smoke else cfg["head_cfg"]); steps = 200 if a.smoke else a.steps; B = 64 if a.smoke else cfg["batch"]
    tr = TH.Data(a.cache, dev); va = TH.Data(a.val_cache, dev); assert tr.enc_hash == va.enc_hash; K = tr.K
    head_cfg.setdefault("scale_target", float(max(15.0, 2.0 * int(tr.T.max()) / tr.K)))                 # as train_heads.py for podsig
    P = None; Bs = 0; pst = None
    if a.pairs:
        pf = torch.load(a.pairs, map_location="cpu", weights_only=False); pa, pb = pf["pairs"][a.thr]; assert pf["cache"] == a.cache or a.smoke; assert len(pa) > 0
        P = {"a": torch.as_tensor(pa, device=dev), "b": torch.as_tensor(pb, device=dev), "start": torch.as_tensor(pf["ep_start"], device=dev), "end": torch.as_tensor(pf["ep_end"], device=dev), "n": len(pa)}
        assert bool((P["start"][P["a"]] != P["start"][P["b"]]).all()); Bs = int(round(B * a.p_st)); pst = {"space": pf["space"], "thr": a.thr, "n_pairs": len(pa)}; del pf
    head = HD.build_head("podsig", tr.D, head_cfg).to(dev)
    zf = tr.z[torch.randperm(tr.N, generator=torch.Generator().manual_seed(0))[:200000].to(dev)].float(); head.mu.copy_(zf.mean(0)); head.sd.copy_(zf.std(0) + 1e-6); del zf
    opt = torch.optim.Adam([{"params": head.critic_params(), "lr": cfg["lr"]}, {"params": [head.raw_lagrange], "lr": cfg["lr_lagrange"]}]); hist = []; it0 = 0; el0 = 0.0; rp = a.out + ".resume"
    if os.path.exists(rp) and not a.smoke:
        ck = torch.load(rp, map_location=dev, weights_only=False); head.load_state_dict(ck["head"]); opt.load_state_dict(ck["opt"]); hist, it0, el0 = ck["hist"], ck["it"], ck["elapsed"]; gen.manual_seed(a.seed * 1000003 + it0)
        print(f"RESUMED at step {it0} ({el0:.0f}s done)", flush=True)
    print(f"HEAD stitch-reg variant {a.variant} reg {a.reg} w {a.w} pairs {P['n'] if P else 0} cfg {head_cfg} din {tr.D} | steps {steps} batch {B} (stitched {Bs}) | device {dev}", flush=True)
    t0 = time.time(); done = it0
    for it in range(it0 + 1, steps + 1):
        bw = TH.batch_pod(tr, B - Bs, cfg, gen); s, g, tgt = bw["s"], bw["g_pos"], bw["k"].float()
        if Bs:
            xs, ys, ts = batch_st(tr.z, P, Bs, gen, K, a.nb_cost, dev); s, g, tgt = torch.cat([s, xs]), torch.cat([g, ys]), torch.cat([tgt, ts])
        es, eg = head.embed(s), head.embed(g); d = head.dscale * HD.iqe_maxmean(es, eg, head.dpc, head.raw_alpha); sq_dev = (d - tgt).relu().square().mean(); emb = torch.cat([es, eg], 0)
        if a.reg == "sig": reg = HD.sigreg_stat(emb, num_proj=head.sig_proj); extra = {}
        elif a.reg == "sv": reg, m_, n_ = svreg(emb); extra = {"slice_std_mean": m_, "slice_std_min": n_}
        else: reg, v_, c_, s_ = vicreg(emb); extra = {"vic_var": v_, "vic_cov": c_}
        lam = F.softplus(head.raw_lagrange); loss = a.w * reg + lam.detach() * sq_dev - lam * (sq_dev.detach() - head.eps ** 2)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); done = it
        if it % (50 if a.smoke else a.log_every) == 0 or it == steps:
            el = el0 + time.time() - t0; nw = B - Bs
            info = {"reg": float(reg), "sq_dev": float(sq_dev), "lagrange": float(lam), "d_within": float(d[:nw].mean()), "k_within": float(tgt[:nw].mean()), "emb_std": float(es.std(0).mean()), "step": it, "it_per_s": (it - it0) / (time.time() - t0)}
            info.update(extra)
            if Bs: info.update(d_st=float(d[nw:].mean()), tgt_st=float(tgt[nw:].mean()), share_st_above=float((d[nw:] > tgt[nw:]).float().mean()))
            hist.append(info); print("STEP " + json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in info.items()}), flush=True)
            if el > 60 * a.max_minutes: print(f"time cap {a.max_minutes} min reached at step {it}", flush=True); break
        if it % a.ckpt_every == 0 and not a.smoke:
            torch.save({"head": head.state_dict(), "opt": opt.state_dict(), "hist": hist, "it": it, "elapsed": el0 + time.time() - t0}, rp + ".tmp"); os.replace(rp + ".tmp", rp)
    train_s = el0 + time.time() - t0; head.eval(); val = TH.validate(head, va, a.pow, torch.Generator(device=dev).manual_seed(1)); fl = TH.flops_per_call(head, tr.D, dev)
    n_par = sum(p.numel() for n, p in head.named_parameters() if n != "raw_lagrange")
    meta = {"kind": "podsig", "variant": a.variant, "din": tr.D, "head_cfg": head_cfg, "train_cfg": {"lr": cfg["lr"], "lr_lagrange": cfg["lr_lagrange"], "p_k1": cfg["p_k1"], "reg": a.reg, "w": a.w, "p_st": a.p_st if P else 0.0, "nb_cost": a.nb_cost, "pairs": a.pairs, "thr": a.thr},
            "stitch": pst, "batch": B, "steps_done": done, "steps_planned": steps, "smoke": a.smoke, "seed": a.seed, "train_seconds": train_s, "gpu": torch.cuda.get_device_name(0) if dev.startswith("cuda") else "cpu",
            "params_used_by_planner": int(n_par), "params_trained": int(n_par) + 1, "flops_per_distance_call_fwd": fl, "val": val, "history": hist, "train_cache": a.cache, "val_cache": a.val_cache, "enc_hash": tr.enc_hash, "time_unit": "macro-step = 2 level-1 steps"}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    torch.save(dict(meta, state_dict={k: v.cpu() for k, v in head.state_dict().items()}), a.out + ".tmp"); os.replace(a.out + ".tmp", a.out); json.dump(meta, open(a.out + ".json", "w"), indent=1)
    print(f"VAL {a.variant} " + json.dumps(val), flush=True); print(f"SAVED {a.out} | {done} steps in {train_s:.0f}s", flush=True)


if __name__ == "__main__":
    main()
