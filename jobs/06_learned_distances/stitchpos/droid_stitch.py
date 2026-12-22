"""Dec 17 (T2): stitched-positive head on DROID views, scored exactly as baselines/distance_droid/train_droid.py (its evaluate()).
Neighbours: DROID level-2 latent (cache/droid_l2w1_train.pt), TRAINING episodes only (mine_pairs.py, K = 1 level-1 step, anchors every
4th state, 4 nearest cross-episode neighbours, tau = q50 of the 1-step distance). Head = podreg architecture, loss = the main experiment's
best variant ('exp', tau 0.2), 50% within-episode + 50% stitched pairs, target k1 + k2 + 1 level-1 steps. No negatives.
  python droid_stitch.py --rep full --out <dir>/sp_s42 --pairs <pairs_l2.pt>      |      --quality <pairs_l2.pt>  (neighbour-quality proxies)"""
import argparse, json, math, os, sys, time
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, "/scratch/js16012/baselines/distance_droid/code"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import heads as HD, train_heads as TH, droid_data as DD, train_droid as TD


def batch_st(z, P, B, gen, c, dev):
    i = torch.randint(0, P["n"], (B,), device=dev, generator=gen); a, b = P["a"][i], P["b"][i]
    sw = torch.rand(B, device=dev, generator=gen) < 0.5; a, b = torch.where(sw, b, a), torch.where(sw, a, b)
    k1m = a - P["start"][a]; k2m = P["end"][b] - 1 - b
    k1 = torch.minimum((torch.rand(B, device=dev, generator=gen) * (k1m + 1).float()).long(), k1m); k2 = torch.minimum((torch.rand(B, device=dev, generator=gen) * (k2m + 1).float()).long(), k2m)
    return z[a - k1], z[b + k2], (k1 + k2).float() + c


def quality(path):
    pf = torch.load(path, map_location="cpu", weights_only=False); pa, pb = [np.asarray(x) for x in pf["pairs"]["q50"]]; st, en = np.asarray(pf["ep_start"]), np.asarray(pf["ep_end"])
    from scipy.stats import spearmanr
    tte_a, tte_b = en[pa] - 1 - pa, en[pb] - 1 - pb; fr_a, fr_b = (pa - st[pa]) / (en[pa] - st[pa]), (pb - st[pb]) / (en[pb] - st[pb]); rng = np.random.default_rng(0); rb = rng.permutation(pb)
    out = {"n_pairs": int(len(pa)), "tau": pf["thr"]["q50"], "share_anchors": pf["stats"]["q50"].get("share_anchors"), "tte_spearman": float(spearmanr(tte_a, tte_b).correlation), "tte_median_abs_diff": float(np.median(np.abs(tte_a - tte_b))),
           "tte_median_abs_diff_random_partner": float(np.median(np.abs(tte_a - (en[rb] - 1 - rb)))), "episode_fraction_spearman": float(spearmanr(fr_a, fr_b).correlation)}
    d = torch.load("/scratch/js16012/hjepa_home/l3cache/droid_l1_train.pt", map_location="cpu", weights_only=False); eps = np.asarray(d["eps"]); T = np.asarray(d["T2"]); del d
    paths = [l.split()[0] for l in open("/scratch/js16012/hjepa_home/droid/droid_paths_minus16_256p.csv") if l.strip()]; perm = np.random.default_rng(0).permutation(len(paths))
    if eps.max() < len(paths):
        pp = [paths[perm[e]].split("/") for e in eps]; lab = np.array([p[2] for p in pp]); day = np.array([p[2] + "/" + p[4] for p in pp]); ep_of = np.repeat(np.arange(len(T)), T)
        out.update(share_same_lab=float((lab[ep_of[pa]] == lab[ep_of[pb]]).mean()), share_same_lab_random_partner=float((lab[ep_of[pa]] == lab[ep_of[rb]]).mean()),
                   share_same_lab_and_day=float((day[ep_of[pa]] == day[ep_of[pb]]).mean()), share_same_lab_and_day_random_partner=float((day[ep_of[pa]] == day[ep_of[rb]]).mean()), n_labs=int(len(set(lab))),
                   note="lab and recording day from the episode path (droid_256p/1.0.1/<lab>/<success|failure>/<day>/...); day within lab is the scene proxy")
    else: out["note"] = "episode ids exceed the CSV length: no lab metadata"
    json.dump(out, open(path + ".quality.json", "w"), indent=1); print("QUALITY " + json.dumps(out), flush=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--rep", choices=DD.REPS); ap.add_argument("--train_cache"); ap.add_argument("--val_cache"); ap.add_argument("--out"); ap.add_argument("--pairs"); ap.add_argument("--quality"); ap.add_argument("--thr", default="q50"); ap.add_argument("--steps", type=int, default=50000)
    ap.add_argument("--batch", type=int, default=1024); ap.add_argument("--seed", type=int, default=42); ap.add_argument("--tau", type=float, default=0.2); ap.add_argument("--loss", default="exp"); ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu"); a = ap.parse_args()
    if a.quality: return quality(a.quality)
    if os.path.exists(a.out + ".json") and not a.smoke: print("already done"); return
    torch.manual_seed(a.seed); dev = a.device; gen = torch.Generator(device=dev).manual_seed(a.seed); trp, vap = TD.CACHES["l1"]; trp, vap = a.train_cache or trp, a.val_cache or vap; rep = "full" if a.rep == "l2" else a.rep; t0 = time.time()
    tr = DD.RepData(trp, dev, rep, max_episodes=300 if a.smoke else 0, phase_seed=0); va = DD.RepData(vap, dev, rep, tf=tr.tf, max_episodes=8 if a.smoke else 0, phase_seed=7)
    cfg = dict(TH.DEF["podreg"]); head_cfg = dict(TH.SMOKE_CFG["podreg"] if a.smoke else cfg["head_cfg"]); steps = 200 if a.smoke else a.steps; B = 64 if a.smoke else a.batch; P = None; Bs = 0
    if a.pairs:
        pf = torch.load(a.pairs, map_location="cpu", weights_only=False); pa, pb = pf["pairs"][a.thr]; pa, pb = np.asarray(pa), np.asarray(pb); ok = (pa < tr.N) & (pb < tr.N); pa, pb = pa[ok], pb[ok]; assert len(pa) > 0
        P = {"a": torch.as_tensor(pa, device=dev), "b": torch.as_tensor(pb, device=dev), "start": torch.as_tensor(pf["ep_start"][: tr.N], device=dev), "end": torch.as_tensor(pf["ep_end"][: tr.N], device=dev), "n": len(pa)}; Bs = B // 2; del pf
    head = HD.build_head("podreg", tr.D, head_cfg).to(dev); zf = tr.z[torch.randperm(tr.N, generator=torch.Generator().manual_seed(0))[:200000].to(dev)]; head.mu.copy_(zf.mean(0)); head.sd.copy_(zf.std(0) + 1e-6); del zf
    opt = torch.optim.Adam(head.parameters(), lr=cfg["lr"]); print(f"DATA rep {a.rep} D {tr.D} train {tr.n_eps} eps {tr.N} states | pairs {P['n'] if P else 0} | steps {steps}", flush=True); hist = []; t1 = time.time()
    for it in range(1, steps + 1):
        bw = TH.batch_pod(tr, B - Bs, cfg, gen); s, g, tgt = bw["s"], bw["g_pos"], bw["k"].float()
        if Bs: xs, ys, ts = batch_st(tr.z, P, Bs, gen, 1.0, dev); s, g, tgt = torch.cat([s, xs]), torch.cat([g, ys]), torch.cat([tgt, ts])
        d = head.distance(s, g); err = d - tgt; hub = F.huber_loss(d, tgt, delta=head.huber_delta, reduction="none"); w = torch.where(err > 0, 2 * (1 - a.tau), 2 * a.tau) if a.loss == "exp" else 1.0
        loss = (w * hub).mean(); opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        if it % (50 if a.smoke else 2500) == 0 or it == steps:
            info = {"loss": float(loss), "d_within": float(d[: B - Bs].mean()), "k_within": float(tgt[: B - Bs].mean()), "step": it, "it_per_s": it / (time.time() - t1)}
            if Bs: info.update(d_st=float(d[B - Bs:].mean()), tgt_st=float(tgt[B - Bs:].mean()))
            hist.append(info); print("STEP " + json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in info.items()}), flush=True)
    head.eval(); val = TD.evaluate(head.distance, TD.embed_of(head), va)
    meta = {"kind": "podreg", "variant": "sp_" + a.loss if P else "pod" + a.loss, "head_cfg": head_cfg, "enc_hash": tr.enc_hash, "train_cache": trp, "val_cache": vap, "rep": a.rep, "din": tr.D, "seed": a.seed, "smoke": a.smoke, "steps_done": steps, "tau": a.tau, "pairs": a.pairs, "n_pairs": P["n"] if P else 0, "train_seconds": time.time() - t1, "history": hist, "val": val,
            "time_unit": "DROID level-1 step (0.2 s)"}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True); torch.save(dict(meta, state_dict={k: v.cpu() for k, v in head.state_dict().items()}), a.out + ".pt"); json.dump(meta, open(a.out + ".json", "w"), indent=1)
    print(f"VAL {meta['variant']} {a.rep} " + json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in val.items()}), flush=True)


if __name__ == "__main__":
    main()
