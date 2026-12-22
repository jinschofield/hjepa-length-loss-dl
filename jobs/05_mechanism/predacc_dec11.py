"""Dec 11: level-2 prediction accuracy on real segments, plain vs length loss (predacc_prediction_dec11.md).  usage: predacc_dec11.py ENV [ENV ...]"""
import json, os, sys, numpy as np, torch
sys.path.insert(0, "/scratch/js16012/H-JEPA_official/h_jepa"); sys.path.insert(0, "/scratch/js16012/tmp/bypass")
from train_l3 import Cache
from models.jepa import segment_states_and_actions
torch.set_num_threads(16); torch.set_grad_enabled(False)
H = os.environ["HJEPA_HOME"]; NMAX = int(os.environ.get("NMAX", 30000)); QUICK = os.environ.get("DQUICK") == "1"
PRE = {"ant": "", "fourroom": "fourroom_", "pusht": "pusht_", "cube": "cube_"}
L1C = {"ant": "l1_val.pt", "fourroom": "fourroom_l1_val.pt", "pusht": "pusht_l1_train.pt", "cube": "cube_l1_val.pt"}
CH = 2000
def stats(rel, zn):
    ok = np.isfinite(rel); rel, zn = rel[ok], zn[ok]; q = np.quantile(zn, [0.2, 0.4, 0.6, 0.8]); b = np.digitize(zn, q)
    return {"median": float(np.median(rel)), "mean": float(rel.mean()), "n": int(ok.sum()),
            "quintile_median": [float(np.median(rel[b == i])) for i in range(5)], "quintile_znorm": [float(np.median(zn[b == i])) for i in range(5)]}
for env in sys.argv[1:]:
    out = f"/scratch/js16012/tmp/bypass/predacc_dec11_{env}.json"; rep = {}
    vc = Cache(f"{H}/l3cache/{L1C[env]}", "cpu"); it = [(e, k) for e in vc.eps for k in range(0, vc.T2[e] - 4)]
    rng = np.random.default_rng(0); nmax = 2000 if QUICK else NMAX; it = [it[i] for i in sorted(rng.choice(len(it), min(nmax, len(it)), replace=False))]
    st = torch.as_tensor([vc.off[e] + k for e, k in it]); E5, A5 = vc.span(st, 5); n = len(st); print(env, "items", n, flush=True)
    for name, a0 in (("plain", "l2o_fixed2"), ("lenloss", "l2o_rand_uni")):
        for s in ("", "_ts43", "_ts44"):
            arm = PRE[env] + a0 + s; ck = f"{H}/ckpts/{env}/{arm}/seed42/{arm}_object.ckpt"
            if not os.path.exists(ck): print("skip", arm); continue
            j = torch.load(ck, map_location="cpu", weights_only=False).eval().get_level(2); d_max = int(j.seg_d_max); d_min = int(getattr(j, "seg_d_min", 1)); fact = bool(getattr(j, "factored", False))
            def enc(L):                                                        # segments of lengths L (list), chunked
                Hs, Cs, Zs = [], [], []
                for c in range(0, n, CH):
                    h, cc, z = segment_states_and_actions(j, E5[c:c + CH], A5[c:c + CH], torch.tensor([L] * len(E5[c:c + CH]), dtype=torch.long), d_max)
                    Hs.append(h.float()); Cs.append(cc.float()); Zs.append(z.float())
                return torch.cat(Hs), torch.cat(Cs), torch.cat(Zs)
            def step(hh, cc, zz, L):
                o = []
                for c in range(0, len(hh), CH):
                    a, b, z = hh[c:c + CH], cc[c:c + CH], zz[c:c + CH]; e_ = j.predict(a[:, None], b[:, None])[:, 0]
                    o.append(e_ if not fact else j.factored_combine(a[:, None], z[:, None], torch.full((a.shape[0], 1), float(L)), e_[:, None])[:, 0])
                return torch.cat(o).float()
            def rel(P, S, E):
                d = (E - S).norm(dim=-1); r = (P - E).norm(dim=-1) / d; r[d < 1e-6] = float("nan"); return r.numpy()
            r = {"arm": arm, "d_min": d_min, "d_max": d_max, "factored": fact, "n_items": n}
            for L in (1, 2, 3, 4):
                if L > d_max: r[f"L{L}"] = None; continue
                h, c, z = enc([L]); P = step(h[:, 0], c[:, 0], z[:, 0], L)
                r[f"L{L}"] = stats(rel(P, h[:, 0], h[:, 1]), z[:, 0].norm(dim=-1).numpy()); r[f"L{L}"]["step_norm_median"] = float((h[:, 1] - h[:, 0]).norm(dim=-1).median())
                r[f"L{L}"]["out_of_training"] = bool(name == "plain" and L != 2) or bool(L < d_min)
            h, c, z = enc([2, 2]); P1 = step(h[:, 0], c[:, 0], z[:, 0], 2); P2 = step(P1, c[:, 1], z[:, 1], 2)
            zn = (z[:, 0].norm(dim=-1) + z[:, 1].norm(dim=-1)).numpy()
            r["chain22"] = stats(rel(P2, h[:, 0], h[:, 2]), zn); r["chain22_first"] = stats(rel(P1, h[:, 0], h[:, 1]), z[:, 0].norm(dim=-1).numpy())
            rep[f"{name}/{s or '_ts42'}"] = r; json.dump(rep, open(out, "w"), indent=1)
            f = lambda k: f"{r[k]['median']:.3f} (q5 {r[k]['quintile_median'][4]:.3f})" if r.get(k) else "NA"
            print(f"{env} {name}{s} dmax {d_max}: L1 {f('L1')} | L2 {f('L2')} | L3 {f('L3')} | L4 {f('L4')} | chain22 {f('chain22')}", flush=True)
print("done", flush=True)
