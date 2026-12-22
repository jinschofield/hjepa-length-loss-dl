"""Dec 16: stitched positives. A podreg head (same architecture, optimiser, batch, budget as baselines/distance podreg) trained on
within-episode positives (podreg's sampler) mixed with cross-episode stitched positives:
  pair (a in episode A, b in episode B) latent near neighbours (mine_pairs.py);  x = A[t_a - 2 k1],  y = B[t_b + 2 k2],
  target = k1 + k2 + nb_cost  (macro-steps; an UPPER bound on the shortest time up to the neighbour jump).
Loss: 'reg' = Huber(d - target) (podreg's);  'exp' = asymmetric Huber, weight 2(1 - tau) where d > target and 2 tau where d < target
(low expectile/quantile: among conflicting targets for the same pair the short ones win).  NO negatives, no push-apart term.
The checkpoint has kind 'podreg' so the planner hook (heads.load_head) loads it unchanged.  Resumes from <out>.resume."""
import argparse, json, os, sys, time
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, "/scratch/js16012/baselines/distance")
import heads as HD, train_heads as TH


def batch_st(z, P, B, gen, K, c, dev):
    i = torch.randint(0, P["n"], (B,), device=dev, generator=gen); a, b = P["a"][i], P["b"][i]
    sw = torch.rand(B, device=dev, generator=gen) < 0.5; a, b = torch.where(sw, b, a), torch.where(sw, a, b)        # nearness is symmetric: use both directions
    k1m = (a - P["start"][a]) // K; k2m = (P["end"][b] - 1 - b) // K
    k1 = torch.minimum((torch.rand(B, device=dev, generator=gen) * (k1m + 1).float()).long(), k1m)
    k2 = torch.minimum((torch.rand(B, device=dev, generator=gen) * (k2m + 1).float()).long(), k2m)
    return z[a - K * k1].float(), z[b + K * k2].float(), (k1 + k2).float() + c


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--cache", required=True); ap.add_argument("--val_cache", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--loss", default="reg", choices=["reg", "exp"]); ap.add_argument("--tau", type=float, default=0.2); ap.add_argument("--pairs", default=None); ap.add_argument("--thr", default=None)
    ap.add_argument("--p_st", type=float, default=0.5); ap.add_argument("--other_cache_pairs", action="store_true", help="T1 wmfilter: pairs mined in the clean latent, same state indexing"); ap.add_argument("--nb_cost", type=float, default=1.0); ap.add_argument("--steps", type=int, default=300000)
    ap.add_argument("--max_minutes", type=float, default=400); ap.add_argument("--seed", type=int, default=42); ap.add_argument("--pow", type=float, default=2.0); ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--log_every", type=int, default=5000); ap.add_argument("--ckpt_every", type=int, default=10000); ap.add_argument("--variant", default=""); ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args(); torch.manual_seed(a.seed); dev = a.device; gen = torch.Generator(device=dev).manual_seed(a.seed)
    if not a.smoke and os.path.exists(a.out): print(f"SAVED already: {a.out}", flush=True); return
    own = a.out + ".owner"; me = os.environ.get("SLURM_JOB_ID", "pid%d" % os.getpid())     # Dec 17: one process per head (a CPU job and a GPU fallback job may both be queued)
    if not a.smoke:
        import subprocess, atexit
        if os.path.exists(own):
            o = open(own).read().strip(); alive = time.time() - os.path.getmtime(own) < 7 * 3600
            if o != me and alive and o.isdigit():
                try: alive = bool(subprocess.run(["squeue", "-j", o, "-h", "-o", "%i"], capture_output=True, text=True, timeout=60).stdout.strip())
                except Exception: pass
            if o != me and alive: print(f"OWNED by job {o}: {a.out} is being trained elsewhere; nothing done", flush=True); return
            os.remove(own)
        try: fd = os.open(own, os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.write(fd, me.encode()); os.close(fd)
        except FileExistsError: print(f"OWNED (race): {a.out}", flush=True); return
        atexit.register(lambda: os.path.exists(own) and open(own).read().strip() == me and os.remove(own))
    cfg = dict(TH.DEF["podreg"]); head_cfg = dict(TH.SMOKE_CFG["podreg"] if a.smoke else cfg["head_cfg"]); steps = 200 if a.smoke else a.steps; B = 64 if a.smoke else cfg["batch"]
    tr = TH.Data(a.cache, dev); va = TH.Data(a.val_cache, dev); assert tr.enc_hash == va.enc_hash; K = tr.K
    P = None; Bs = 0
    if a.pairs:
        pf = torch.load(a.pairs, map_location="cpu", weights_only=False); pa, pb = pf["pairs"][a.thr]; assert pf["cache"] == a.cache or a.smoke or a.other_cache_pairs, (pf["cache"], a.cache)
        assert len(pa) > 0, "no stitched pairs under this threshold"; assert int(max(pa.max(), pb.max())) < tr.N
        P = {"a": torch.as_tensor(pa, device=dev), "b": torch.as_tensor(pb, device=dev), "start": torch.as_tensor(pf["ep_start"], device=dev), "end": torch.as_tensor(pf["ep_end"], device=dev), "n": len(pa)}
        assert bool((P["start"][P["a"]] != P["start"][P["b"]]).all()), "a stitched pair lies inside one episode"; Bs = int(round(B * a.p_st)); pst = {"space": pf["space"], "thr": a.thr, "tau_latent": pf["thr"].get(a.thr), "n_pairs": len(pa), "stats": pf["stats"].get(a.thr)}; del pf
    head = HD.build_head("podreg", tr.D, head_cfg).to(dev)
    zf = tr.z[torch.randperm(tr.N, generator=torch.Generator().manual_seed(0))[:200000].to(dev)].float(); head.mu.copy_(zf.mean(0)); head.sd.copy_(zf.std(0) + 1e-6); del zf
    opt = torch.optim.Adam(head.parameters(), lr=cfg["lr"]); hist = []; it0 = 0; el0 = 0.0; rp = a.out + ".resume"
    if os.path.exists(rp) and not a.smoke:
        ck = torch.load(rp, map_location=dev, weights_only=False); head.load_state_dict(ck["head"]); opt.load_state_dict(ck["opt"]); hist, it0, el0 = ck["hist"], ck["it"], ck["elapsed"]; gen.manual_seed(a.seed * 1000003 + it0)      # sampler reseeded at the resume step
        print(f"RESUMED at step {it0} ({el0:.0f}s done) | HANDOVER: job {me} on device {dev} continues from the resume file (head and Adam state restored; sampler reseeded from seed and step)", flush=True)
    print(f"HEAD stitch variant {a.variant} loss {a.loss} tau {a.tau} p_st {a.p_st if P else 0} nb_cost {a.nb_cost} pairs {P['n'] if P else 0} din {tr.D} | train {tr.n_eps} eps {tr.N} states | steps {steps} batch {B} (stitched {Bs}) | device {dev}", flush=True)
    t0 = time.time(); done = it0; hd = head.huber_delta
    for it in range(it0 + 1, steps + 1):
        bw = TH.batch_pod(tr, B - Bs, cfg, gen); s, g, tgt = bw["s"], bw["g_pos"], bw["k"].float()
        if Bs:
            xs, ys, ts = batch_st(tr.z, P, Bs, gen, K, a.nb_cost, dev); s, g, tgt = torch.cat([s, xs]), torch.cat([g, ys]), torch.cat([tgt, ts])
        d = head.distance(s, g); err = d - tgt; hub = F.huber_loss(d, tgt, delta=hd, reduction="none")
        w = torch.where(err > 0, 2 * (1 - a.tau), 2 * a.tau) if a.loss == "exp" else torch.ones_like(err)
        loss = (w * hub).mean(); opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); done = it
        if it % (50 if a.smoke else a.log_every) == 0 or it == steps:
            el = el0 + time.time() - t0; nw = B - Bs
            info = {"loss": float(loss), "huber_within": float(hub[:nw].mean()), "d_within": float(d[:nw].mean()), "k_within": float(tgt[:nw].mean()), "bias_within": float(err[:nw].mean()), "step": it, "it_per_s": (it - it0) / (time.time() - t0)}
            if Bs: info.update(huber_st=float(hub[nw:].mean()), d_st=float(d[nw:].mean()), tgt_st=float(tgt[nw:].mean()), bias_st=float(err[nw:].mean()), share_st_below=float((err[nw:] < 0).float().mean()))
            hist.append(info); print("STEP " + json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in info.items()}), flush=True)
            if el > 60 * a.max_minutes: print(f"time cap {a.max_minutes} min reached at step {it}", flush=True); break
        if it % a.ckpt_every == 0 and not a.smoke:
            torch.save({"head": head.state_dict(), "opt": opt.state_dict(), "hist": hist, "it": it, "elapsed": el0 + time.time() - t0}, rp + ".tmp"); os.replace(rp + ".tmp", rp)
    train_s = el0 + time.time() - t0; head.eval()
    val = TH.validate(head, va, a.pow, torch.Generator(device=dev).manual_seed(1)); fl = TH.flops_per_call(head, tr.D, dev)
    n_par = sum(p.numel() for p in head.parameters())
    meta = {"kind": "podreg", "variant": a.variant, "din": tr.D, "head_cfg": head_cfg, "train_cfg": {"lr": cfg["lr"], "p_k1": cfg["p_k1"], "loss": a.loss, "tau": a.tau, "p_st": a.p_st if P else 0.0, "nb_cost": a.nb_cost, "pairs": a.pairs, "thr": a.thr},
            "stitch": pst if P else None, "batch": B, "steps_done": done, "steps_planned": steps, "smoke": a.smoke, "seed": a.seed, "train_seconds": train_s, "gpu": torch.cuda.get_device_name(0) if dev.startswith("cuda") else "cpu",
            "params_used_by_planner": int(n_par), "params_trained": int(n_par), "flops_per_distance_call_fwd": fl, "val": val, "history": hist, "train_cache": a.cache, "val_cache": a.val_cache, "enc_hash": tr.enc_hash, "time_unit": "macro-step = 2 level-1 steps"}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    torch.save(dict(meta, state_dict={k: v.cpu() for k, v in head.state_dict().items()}), a.out + ".tmp"); os.replace(a.out + ".tmp", a.out); json.dump(meta, open(a.out + ".json", "w"), indent=1)
    print(f"VAL {a.variant} " + json.dumps(val), flush=True); print(f"SAVED {a.out} | {done} steps in {train_s:.0f}s" + (f" | GPU peak {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GiB" if dev.startswith("cuda") else ""), flush=True)


if __name__ == "__main__":
    main()
