"""Dec 19: relative distance. Does the length loss teach how far a move goes from its start?
Implements the measurement filed in /scratch/js16012/tmp/bypass/reldist_prediction_dec19.md (filed before any result).

Data: the level-1 VALIDATION cache of each environment (frozen level-1 states and action embeddings, the stream the upper level
is trained on) and the xy field of the validation h5 file (frame = episode offset + level-1 step * frameskip).
Segments: a start (episode, level-1 step t) and a length l in {1, 2, 3} level-1 steps ("blocks"). The validation episodes are cut
into two halves (seed 0); in each half, distinct starts are drawn without replacement and the three lengths get the same number of
segments. Probes are fitted on the segments of one half and scored on the segments of the other half; every model of an environment
sees the same segments and the same split.

Inputs of every read-out: z_t = the upper level's encoder at the start state, u = the upper level's action encoder on the l level-1
action embeddings of the segment (the pooled macro-action latent, before action_embed and without the duration embedding).
  M1  elapsed blocks: test accuracy of a fresh linear probe (multinomial logistic regression) and of a fresh one-hidden-layer MLP
      from (z_t, u) to l.  For a model with a 3-way length head: the accuracy of its own head on (z_t, action_embed(u)), as trained.
  M2  displacement: test R^2 of a fresh linear probe (ridge, lambda 1 on standardised inputs) from (z_t, u) to the real displacement.
      Reading fixed BEFORE any result: the target is the scalar distance ||xy(t + l) - xy(t)||, the same quantity M3 correlates
      with ("how far").  The R^2 for the 2-d displacement vector is stored next to it as the second reading.
  M3  latent displacement: Spearman correlation between ||P(z_t, u, 2) - z_t|| and the scalar real displacement over the segments of
      all three lengths; P = the upper predictor with history 1 and conditioning action_embed(u) + dur_embed(2 / d_max).
The plain model (fixed length 2) has seen only length 2: its action encoder gets lengths 1 and 3 out of distribution (length 3 needs
a chunk one slot wider than in its training).  All numbers go to RD_OUT (json).  No evaluation task trajectory is read.

usage: diag_reldist.py     env: RD_N segments per length per environment (default 4000), RD_EPOCHS MLP epochs (60), RD_OUT."""
import json, os, sys, time, numpy as np, torch, h5py
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from omegaconf import OmegaConf
from train_l3 import Cache
from models.jepa import segment_states_and_actions

H = os.environ["HJEPA_HOME"]; dev = "cuda" if torch.cuda.is_available() else "cpu"
N_PER = int(os.environ.get("RD_N", 4000)); EPOCHS = int(os.environ.get("RD_EPOCHS", 60))
OUT = os.environ.get("RD_OUT", "/scratch/js16012/tmp/bypass/reldist/results.json")
LENGTHS = (1, 2, 3); LMAX = 3
ENVS = {
    "ant": dict(cache="l1_val.pt", h5="visual_antmaze_medium_stitch_val.h5",
                models=dict(plain="l2o_fixed2", no_loss="l2o_rand_uni_nd", length_loss="l2o_rand_uni")),
    "fourroom": dict(cache="fourroom_l1_val.pt", h5="fourroom_tp35_d1_val.h5",                      # no seed-42 no-loss model exists for FourRoom
                     models=dict(plain="fourroom_l2o_fixed2", no_loss=None, length_loss="fourroom_l2o_rand_uni")),
}
TS = os.environ.get("RD_TS")                                                                                  # Dec 19 amendment: the same test at training seed 43 or 44 (run names end in _ts<seed>)
if TS:
    ENVS["fourroom"]["models"]["no_loss"] = "fourroom_l2o_rand_uni_nd"
    for _spec in ENVS.values(): _spec["models"] = {k: f"{v}_ts{TS}" for k, v in _spec["models"].items()}
DUR = os.environ.get("RD_DUR") == "1"                                                                         # Dec 19 duration tests D2, D2b, D3a (duration_prediction_dec19.md): no probes, same segments
EXPECT = {"plain": ("fixed", 2, 2, 0.1), "no_loss": ("random", 1, 3, 0.0), "length_loss": ("random", 1, 3, 0.1)}   # mode, d_min, d_max, head weight


def spearman(x, y):
    from scipy.stats import spearmanr
    return float(spearmanr(np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)).correlation)


def r2_score(Y, P):
    return float(1 - ((Y - P) ** 2).sum() / ((Y - Y.mean(0)) ** 2).sum())


def ridge(Xf, Yf, Xt, lam=1.0):
    """Standardise with the fit half, ridge with an unpenalised intercept, float64. Returns the predictions on Xt."""
    Xf, Yf, Xt = Xf.double(), Yf.double(), Xt.double(); mu, sd = Xf.mean(0), Xf.std(0) + 1e-8
    A = torch.cat([(Xf - mu) / sd, torch.ones(len(Xf), 1, dtype=torch.float64, device=Xf.device)], 1)
    G = A.T @ A + lam * torch.eye(A.shape[1], dtype=torch.float64, device=Xf.device); G[-1, -1] -= lam
    W = torch.linalg.solve(G, A.T @ Yf)
    return torch.cat([(Xt - mu) / sd, torch.ones(len(Xt), 1, dtype=torch.float64, device=Xt.device)], 1) @ W


def classify(Xf, yf, Xt, yt, hidden, seed=0):
    """Fresh probe for the length class. hidden None: multinomial logistic regression (L-BFGS, weight decay 1e-4).
    hidden k: one hidden layer of k ReLU units (AdamW lr 1e-3, weight decay 1e-4, batch 256, EPOCHS epochs). No early stopping."""
    torch.manual_seed(seed); mu, sd = Xf.mean(0), Xf.std(0) + 1e-6; A, B = (Xf - mu) / sd, (Xt - mu) / sd; d = A.shape[1]
    ce = torch.nn.functional.cross_entropy
    if hidden is None:
        net = torch.nn.Linear(d, len(LENGTHS)).to(Xf.device); torch.nn.init.zeros_(net.weight); torch.nn.init.zeros_(net.bias)
        opt = torch.optim.LBFGS(net.parameters(), lr=1.0, max_iter=500, history_size=20, line_search_fn="strong_wolfe")
        def closure():
            opt.zero_grad(); loss = ce(net(A), yf) + 0.5e-4 * (net.weight ** 2).sum(); loss.backward(); return loss
        opt.step(closure)
    else:
        net = torch.nn.Sequential(torch.nn.Linear(d, hidden), torch.nn.ReLU(), torch.nn.Linear(hidden, len(LENGTHS))).to(Xf.device)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4); g = torch.Generator(device="cpu").manual_seed(seed)
        for _ in range(EPOCHS):
            perm = torch.randperm(len(A), generator=g).to(Xf.device)
            for i in range(0, len(A), 256):
                ix = perm[i : i + 256]; opt.zero_grad(); ce(net(A[ix]), yf[ix]).backward(); opt.step()
    with torch.no_grad():
        pf, pt = net(A).argmax(-1), net(B).argmax(-1)
    out = {"acc": float((pt == yt).float().mean()), "acc_fit_half": float((pf == yf).float().mean())}
    for k, L in enumerate(LENGTHS): out[f"acc_len{L}"] = float((pt[yt == k] == k).float().mean())
    return out


def run_env(env, spec):
    t0 = time.time(); vc = Cache(f"{H}/l3cache/{spec['cache']}", dev)
    f = h5py.File(f"{H}/{spec['h5']}", "r"); XY = np.asarray(f["xy"][:], dtype=np.float64); EP_OFF = f["ep_offset"][:]; EP_LEN = f["ep_len"][:]
    fss = {int(EP_LEN[e]) // vc.T2[e] for e in vc.eps}; assert len(fss) == 1, fss; fs = fss.pop()
    rng = np.random.default_rng(0); eps = sorted(vc.eps); perm = rng.permutation(len(eps)); half = len(eps) // 2
    groups = {"fit": [eps[i] for i in perm[:half]], "test": [eps[i] for i in perm[half:]]}
    cands = {g: [(e, t) for e in el for t in range(0, vc.T2[e] - LMAX)] for g, el in groups.items()}           # t + 3 <= T2 - 1: every length fits at every start
    n = min(N_PER // 2, min(len(c) for c in cands.values()) // len(LENGTHS))                                   # per length, per half
    E, T, L, G = [], [], [], []
    for gi, g in enumerate(("fit", "test")):
        sel = rng.permutation(len(cands[g]))[: len(LENGTHS) * n]
        for k, s in enumerate(sel):
            e, t = cands[g][s]; E.append(e); T.append(t); L.append(LENGTHS[k % len(LENGTHS)]); G.append(gi)
    E, T, L, G = np.array(E), np.array(T), np.array(L), np.array(G); N = len(E)
    off = np.array([vc.off[e] for e in E]); raw0 = EP_OFF[E] + T * fs; raw1 = EP_OFF[E] + (T + L) * fs
    assert (raw1 < EP_OFF[E] + EP_LEN[E]).all()
    dxy = torch.tensor(XY[raw1] - XY[raw0], dtype=torch.float64, device=dev); dist = dxy.norm(dim=1, keepdim=True)
    starts = torch.as_tensor(off + T, dtype=torch.long, device=dev); Lt = torch.as_tensor(L, dtype=torch.long, device=dev)
    fit = torch.as_tensor(G == 0, device=dev); test = ~fit; y = Lt - 1; rows = torch.arange(N, device=dev)
    seg = {"per_length_fit_half": int(n), "per_length_test_half": int(n), "per_length_total": int(2 * n), "total": int(N), "frameskip": int(fs),
           "val_episodes": len(eps), "episodes_fit_half": len(groups["fit"]), "episodes_test_half": len(groups["test"]),
           "candidate_starts_fit_half": len(cands["fit"]), "candidate_starts_test_half": len(cands["test"]),
           "real_dist_mean_by_length": {str(l): float(dist[Lt == l].mean()) for l in LENGTHS},
           "real_dist_median_by_length": {str(l): float(dist[Lt == l].median()) for l in LENGTHS},
           "spearman_length_vs_real_dist": spearman(L, dist[:, 0].cpu().numpy()),
           "r2_dist_from_length_onehot": None, "displacement_field": f"{spec['h5']}['xy'] at frame ep_offset + level-1 step * {fs}", "cache": spec["cache"]}
    onehot = torch.nn.functional.one_hot(y, len(LENGTHS)).double()
    seg["r2_dist_from_length_onehot"] = r2_score(dist[test], ridge(onehot[fit], dist[fit], onehot[test], lam=1e-6))
    print(f"[{env}] cache {spec['cache']}: {len(eps)} val episodes, frameskip {fs}; {N} segments = {n} per length per half; real distance by length "
          f"{seg['real_dist_mean_by_length']}; length alone: Spearman {seg['spearman_length_vs_real_dist']:.3f}, R2 {seg['r2_dist_from_length_onehot']:.3f} ({time.time() - t0:.0f}s)", flush=True)
    res = {"segments": seg, "models": {}}
    for role, name in spec["models"].items():
        if name is None:
            res["models"][role] = None; print(f"[{env}] {role}: no model (not run)", flush=True); continue
        run = f"{H}/ckpts/{env}/{name}/seed42"; sg = OmegaConf.load(f"{run}/config.yaml").level2.segmentation
        got = (str(sg.mode), int(sg.d_min), int(sg.d_max), float(sg.dur_loss_weight)); assert got == EXPECT[role], (role, name, got)
        m = torch.load(f"{run}/{name}_object.ckpt", map_location="cpu", weights_only=False).to(dev).eval(); j = m.get_level(2)
        for p in m.parameters(): p.requires_grad_(False)
        d_max, d_min = int(j.seg_d_max), int(j.seg_d_min); assert (d_min, d_max) == got[1:3], (d_min, d_max, got); assert not bool(getattr(j, "factored", False))
        with torch.no_grad():
            h0, hE, u, lat, lat_true = [], [], [], [], []; p2s, psws = [], []
            for i in range(0, N, 1024):
                sl = slice(i, i + 1024); emb, act = vc.span(starts[sl], LMAX + 1); B = emb.shape[0]; l = Lt[sl]
                hh = j.encoder.encode_info({"x": emb}, key="x")["embed"].view(B, LMAX + 1, -1).float(); a0 = hh[:, 0]
                uu = torch.zeros(B, int(j.action_encoder.output_dim), device=dev)
                for Lv in LENGTHS:                                                              # chunk width = the model's own d_max; one slot wider only where the length exceeds it
                    ix = (l == Lv).nonzero()[:, 0]
                    if len(ix) == 0: continue
                    W = max(Lv, d_max); valid = (torch.arange(W, device=dev) < Lv)[None, None].expand(len(ix), 1, W)
                    ch = act[ix][:, None, :W] * valid[..., None].to(act.dtype); uu[ix] = j.action_encoder(ch, ~valid)[:, 0].float()
                ce_ = j.action_embed(uu[:, None]).float()
                p2 = j.predict(a0[:, None], ce_ + j.dur_embed(torch.full((1, 1, 1), 2 / d_max, device=dev)).float())[:, 0].float()
                pt = j.predict(a0[:, None], ce_ + j.dur_embed((l.float() / d_max)[:, None, None]).float())[:, 0].float()
                lsw = torch.where(l == 1, torch.full_like(l, 3), torch.where(l == 3, torch.full_like(l, 1), l))       # D2b: duration input 1 <-> 3, latent action unchanged
                psws.append(j.predict(a0[:, None], ce_ + j.dur_embed((lsw.float() / d_max)[:, None, None]).float())[:, 0].float()); p2s.append(p2)
                h0.append(a0); hE.append(hh[torch.arange(B, device=dev), l]); u.append(uu); lat.append((p2 - a0).norm(dim=-1)); lat_true.append(pt)
            h0, hE, u, lat, pt = torch.cat(h0), torch.cat(hE), torch.cat(u), torch.cat(lat), torch.cat(lat_true)
            # wiring check against the training path (segment_states_and_actions) on the lengths the model was trained with
            ck_ix = ((Lt >= d_min) & (Lt <= d_max)).nonzero()[:256, 0]; emb, act = vc.span(starts[ck_ix], LMAX + 1)
            h_ref, _, u_ref = segment_states_and_actions(j, emb, act, Lt[ck_ix][:, None], d_max)
            chk_h = float((h_ref[:, 0].float() - h0[ck_ix]).abs().max()); chk_u = float((u_ref[:, 0].float() - u[ck_ix]).abs().max())
            assert chk_h < 1e-3 and chk_u < 1e-3, (chk_h, chk_u)
            move = (hE - h0).norm(dim=-1).clamp_min(1e-8)
            r = {"name": name, "ckpt": f"{run}/{name}_object.ckpt", "segmentation": dict(mode=got[0], d_min=got[1], d_max=got[2], dur_loss_weight=got[3]),
                 "state_dim": int(h0.shape[1]), "latent_action_dim": int(u.shape[1]), "check_vs_training_path_max_abs": {"state": chk_h, "latent_action": chk_u},
                 "out_of_distribution_lengths": [l for l in LENGTHS if not d_min <= l <= d_max],
                 "pred_err_over_true_move_true_length_input_median": {str(l): float(((pt - hE).norm(dim=-1) / move)[Lt == l].median()) for l in LENGTHS},
                 "latent_true_move_median_by_length": {str(l): float(move[Lt == l].median()) for l in LENGTHS},
                 "latent_pred_move_len2_input_median_by_length": {str(l): float(lat[Lt == l].median()) for l in LENGTHS}}
            own = None
            if int(j.dur_head(torch.cat([h0[:2], j.action_embed(u[:2]).float()], -1)).shape[-1]) == len(LENGTHS) and d_min == 1:
                pl = j.dur_head(torch.cat([h0, j.action_embed(u).float()], -1)).argmax(-1) + d_min
                own = {"acc_test_half": float((pl[test] == Lt[test]).float().mean()), "acc_all": float((pl == Lt).float().mean()), "n_test_half": int(test.sum()), "n_all": int(N),
                       "trained": bool(got[3] > 0)}
                for l in LENGTHS: own[f"acc_len{l}_all"] = float((pl[Lt == l] == l).float().mean())
        if DUR:
            with torch.no_grad():
                p2a, pswa = torch.cat(p2s), torch.cat(psws); mv2 = ((hE - h0) ** 2).sum(-1)
                def nerr(P):                                                             # per true duration: sum of squared errors / sum of squared true moves (primary), and the per-segment ratio
                    e = ((P - hE) ** 2).sum(-1); o = {}
                    for l_ in LENGTHS:
                        k = Lt == l_; o[str(l_)] = {"nmse": float(e[k].sum() / mv2[k].sum()), "mean_ratio": float((e[k] / mv2[k].clamp_min(1e-12)).mean()), "median_ratio": float((e[k] / mv2[k].clamp_min(1e-12)).median()), "n": int(k.sum())}
                    for q in ("nmse", "mean_ratio", "median_ratio"): o["mean_over_durations_" + q] = float(np.mean([o[str(l_)][q] for l_ in LENGTHS]))
                    return o
                mm = {str(l_): float(lat[Lt == l_].mean()) for l_ in LENGTHS}
                # is the history-1 call the first position of the training call (3 segments, history 3)?
                okn = (T + LMAX + 4 <= np.array([vc.T2[e] for e in E]) - 1) & (L >= d_min) & (L <= d_max); ci = torch.as_tensor(np.nonzero(okn)[0][:512], device=dev)
                emb, act = vc.span(starts[ci], LMAX + 5); sl3 = torch.stack([Lt[ci], torch.full_like(Lt[ci], 2), torch.full_like(Lt[ci], 2)], 1)
                h3, c3, _ = segment_states_and_actions(j, emb, act, sl3, d_max); pr3 = j.predict(h3[:, :3], c3[:, :3]).float()
                dchk = (pr3[:, 0] - pt[ci]).norm(dim=-1) / (hE[ci] - h0[ci]).norm(dim=-1).clamp_min(1e-8)
                e3 = ((pr3 - h3[:, 1:4].float()) ** 2).sum(-1); m3_ = ((h3[:, 1:4].float() - h3[:, :3].float()) ** 2).sum(-1)
                r["D"] = {"error_true_duration_input": nerr(pt), "error_swapped_1_3_input": nerr(pswa), "error_constant_2_input": nerr(p2a),
                          "duration_input_value_given": {str(l_): l_ / d_max for l_ in LENGTHS}, "duration_input_value_in_training": sorted({l_ / d_max for l_ in range(d_min, d_max + 1)}),
                          "pred_move_len2_input_mean_by_encoded_duration": mm, "ratio_3_over_1": mm["3"] / mm["1"],
                          "history_check": {"n": int(len(ci)), "first_position_of_training_call_vs_history1_call_max_rel_diff": float(dchk.max()), "median_rel_diff": float(dchk.median()),
                                            "training_call_nmse_by_position": [float(e3[:, k_].sum() / m3_[:, k_].sum()) for k_ in range(3)]}}
            res["models"][role] = r; d_ = r["D"]
            print(f"[{env}] {role} ({name}): D2 nmse true {d_['error_true_duration_input']['mean_over_durations_nmse']:.4f} swap {d_['error_swapped_1_3_input']['mean_over_durations_nmse']:.4f} | "
                  f"D3a ratio {d_['ratio_3_over_1']:.3f} | history check max {d_['history_check']['first_position_of_training_call_vs_history1_call_max_rel_diff']:.2e} n {len(ci)} ({time.time() - t0:.0f}s)", flush=True)
            del m, j; continue
        X = torch.cat([h0, u], 1)
        m1 = {"chance": 1 / 3, "n_fit": int(fit.sum()), "n_test": int(test.sum()),
              "linear": classify(X[fit], y[fit], X[test], y[test], None), "mlp": classify(X[fit], y[fit], X[test], y[test], 256),
              "linear_u_only": classify(u[fit], y[fit], u[test], y[test], None), "linear_z_only": classify(h0[fit], y[fit], h0[test], y[test], None), "own_head": own}
        m2 = {"n_fit": int(fit.sum()), "n_test": int(test.sum()), "ridge_lambda": 1.0}
        for tag, Y in (("dist", dist), ("vec", dxy)):
            for ftag, F_ in (("zu", X), ("z_only", h0), ("u_only", u)):
                P = ridge(F_[fit], Y[fit], F_[test]); m2[f"r2_{tag}_{ftag}"] = r2_score(Y[test], P)
                if ftag == "zu":
                    m2[f"r2_{tag}_zu_fit_half"] = r2_score(Y[fit], ridge(F_[fit], Y[fit], F_[fit]))
                    m2[f"r2_{tag}_zu_within_length"] = {str(l): r2_score(Y[test][Lt[test] == l], P[Lt[test] == l]) for l in LENGTHS}
                    m2[f"n_test_by_length"] = {str(l): int((Lt[test] == l).sum()) for l in LENGTHS}
        latn, dn = lat.cpu().numpy(), dist[:, 0].cpu().numpy(); Ln = L
        m3 = {"n": int(N), "spearman_all": spearman(latn, dn), "spearman_test_half": spearman(latn[G == 1], dn[G == 1]), "n_test_half": int((G == 1).sum()),
              "spearman_within_length": {str(l): spearman(latn[Ln == l], dn[Ln == l]) for l in LENGTHS}, "n_by_length": {str(l): int((Ln == l).sum()) for l in LENGTHS},
              "spearman_latent_move_vs_length": spearman(latn, Ln)}
        r.update(M1=m1, M2=m2, M3=m3); res["models"][role] = r
        print(f"[{env}] {role} ({name}): M1 linear {m1['linear']['acc']:.3f} mlp {m1['mlp']['acc']:.3f} own head {own['acc_test_half'] if own else None} | "
              f"M2 R2 dist {m2['r2_dist_zu']:.3f} (vector {m2['r2_vec_zu']:.3f}) | M3 Spearman {m3['spearman_all']:.3f} | checks: state {chk_h:.1e} latent {chk_u:.1e}, "
              f"pred err/move {r['pred_err_over_true_move_true_length_input_median']} ({time.time() - t0:.0f}s)", flush=True)
        del m, j
    return res


def verdict(R):
    """P1-P3 and the rule exactly as filed. A prediction that needs a missing model in one environment is None there."""
    def val(env, role, fn):
        r = R[env]["models"].get(role); return None if r is None else fn(r)
    def both(parts):
        parts = list(parts); return False if any(p is False for p in parts) else (None if any(p is None for p in parts) else True)
    def ge(a, b, thr): return None if a is None or b is None else bool(a - b >= thr)
    V = {"per_env": {}}
    readers = {"P1_diff": (lambda r: r["M1"]["linear"]["acc"], 0.15), "P2": (lambda r: r["M2"]["r2_dist_zu"], 0.05),
               "P2_vector_reading": (lambda r: r["M2"]["r2_vec_zu"], 0.05), "P3": (lambda r: r["M3"]["spearman_all"], 0.10)}
    for env in R:
        d = {}
        for k, (fn, thr) in readers.items():
            a, b = val(env, "length_loss", fn), val(env, "no_loss", fn)
            d[k] = {"length_loss": a, "no_loss": b, "difference": None if a is None or b is None else a - b, "threshold": thr, "holds": ge(a, b, thr)}
        a = val(env, "length_loss", readers["P1_diff"][0]); d["P1_level"] = {"length_loss": a, "threshold": 0.80, "holds": None if a is None else bool(a >= 0.80)}
        V["per_env"][env] = d
    pe = V["per_env"]
    V["P1"] = both([pe[e]["P1_diff"]["holds"] for e in pe] + [pe[e]["P1_level"]["holds"] for e in pe])
    for k in ("P2", "P2_vector_reading", "P3"): V[k] = both(pe[e][k]["holds"] for e in pe)
    def rule(p1, p2, p3):
        if p1 is False: return "REFUTED"
        if p1 is True and (p2 is True or p3 is True): return "SUPPORTED"
        if p1 is True and p2 is False and p3 is False: return "length only"
        return "NOT DECIDABLE AS FILED (a needed model is missing)"
    V["rule"] = rule(V["P1"], V["P2"], V["P3"]); V["rule_with_vector_reading_of_M2"] = rule(V["P1"], V["P2_vector_reading"], V["P3"])
    return V


if __name__ == "__main__":
    torch.manual_seed(0); np.random.seed(0); t0 = time.time()
    print(f"device {dev}; {N_PER} segments per length per environment (before the cap); MLP epochs {EPOCHS}; out {OUT}", flush=True)
    R = {env: run_env(env, spec) for env, spec in ENVS.items()}
    out = {"filed": "/scratch/js16012/tmp/bypass/reldist_prediction_dec19.md", "training_seed": int(TS or 42), "device": dev, "RD_N": N_PER, "mlp_epochs": EPOCHS,
           "envs": R, "verdict": None if DUR else verdict(R)}
    os.makedirs(os.path.dirname(OUT), exist_ok=True); json.dump(out, open(OUT, "w"), indent=1)
    if not DUR: print("VERDICT", json.dumps({k: v for k, v in out["verdict"].items() if k != "per_env"}), flush=True)
    print(f"saved {OUT} ({time.time() - t0:.0f}s)", flush=True)
