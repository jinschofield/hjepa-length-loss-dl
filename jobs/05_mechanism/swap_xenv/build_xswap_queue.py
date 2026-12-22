"""Dec 10: cross-model stored-set swap.  For one environment, writes two replacement level-2 queues (read through QUEUE_OVERRIDE in hierarchical_solver.py):
  <env>_xin.pt  : the PLAIN model's stored set, mapped into the LENGTH-LOSS model's latent-action coordinates  (run on the length-loss model)
  <env>_xout.pt : the LENGTH-LOSS model's stored set, mapped into the PLAIN model's coordinates                (run on the plain model)
The two action encoders have unrelated coordinates, so a raw copy would be meaningless.  Both models share the frozen level 1, so the same training
segments can be encoded by both: a linear map (least squares with bias) is fitted on paired codes of segments of length 1 and 2 (the lengths both
encoders accept; plain d_max = 2), 80/20 split.  Checks printed and saved (<env>_xswap_check.json): held-out R2 per direction and length, and the
round trip (length-loss length-2 codes mapped into plain space vs plain's real stored set: mean shift, std ratio, box ratio).  CPU only, run inside a job.
usage: build_xswap_queue.py <env>   (env in ant cube pusht fourroom)"""
import json, os, sys, numpy as np, torch
sys.path.insert(0, "/scratch/js16012/H-JEPA_official/h_jepa")
from train_l3 import Cache
from models.jepa import segment_states_and_actions
H = os.environ["HJEPA_HOME"]; env = sys.argv[1]; torch.manual_seed(0); rng = np.random.default_rng(0); NSEG = 4; NPAIR = 12000
OUT = "/scratch/js16012/tmp/bypass/swap_xenv/queues"
pre = "" if env == "ant" else f"{env}_"; PLAIN, LL = f"{pre}l2o_fixed2", f"{pre}l2o_rand_uni"
vc = Cache(f"{H}/l3cache/{ {'ant': 'l1_train.pt', 'fourroom': 'fourroom_l1_train.pt', 'pusht': 'pusht_l1_train.pt', 'cube': 'cube_l1_train.pt'}[env] }", "cpu")
def load(arm, twin):
    t = f"{arm}_fd2" if twin else arm; ck = f"{H}/ckpts/{env}/{t}/seed42/{t}_object.ckpt"
    return torch.load(ck, map_location="cpu", weights_only=False).eval().get_level(2)
jp, jl = load(PLAIN, False), load(LL, False)
qp, ql = load(PLAIN, True).get_latent_action_queue().float(), load(LL, True).get_latent_action_queue().float()        # the queues the planner reads (fd2 twins)
for nm, j, q in (("plain", jp, qp), ("lenloss", jl, ql)):
    qf = j.get_latent_action_queue().float(); print(nm, "twin queue", tuple(q.shape), "equals full-model queue:", bool(qf.shape == q.shape and torch.allclose(qf, q)), flush=True)
eps = [e for e in vc.eps if vc.T2[e] >= 3 * NSEG + 2]; rng.shuffle(eps); it = []
for e in eps:
    ks = np.arange(0, vc.T2[e] - (3 * NSEG + 2) + 1, 2)
    for k in rng.choice(ks, min(3, len(ks)), replace=False): it.append(vc.off[e] + int(k))
    if len(it) * NSEG >= NPAIR: break
st = torch.as_tensor(it, dtype=torch.long); lens = torch.as_tensor(rng.integers(1, 3, size=(len(st), NSEG)), dtype=torch.long)   # lengths 1 or 2
cp, cl, L3 = [], [], []
with torch.no_grad():
    for c in range(0, len(st), 500):
        e2, a2 = vc.span(st[c:c + 500], 3 * NSEG + 2); ln = lens[c:c + 500]
        cp.append(segment_states_and_actions(jp, e2, a2, ln, int(jp.seg_d_max))[2].float().reshape(-1, qp.shape[-1]))
        cl.append(segment_states_and_actions(jl, e2, a2, ln, int(jl.seg_d_max))[2].float().reshape(-1, ql.shape[-1]))
        L3.append(segment_states_and_actions(jl, e2, a2, torch.full_like(ln, 2), int(jl.seg_d_max))[2].float().reshape(-1, ql.shape[-1]))
cp, cl, l2codes = torch.cat(cp), torch.cat(cl), torch.cat(L3); lf = lens.reshape(-1); n = len(cp); perm = torch.randperm(n); tr, te = perm[: int(0.8 * n)], perm[int(0.8 * n):]
def fit(x, y):
    X = torch.cat([x, torch.ones(len(x), 1)], 1); return torch.linalg.lstsq(X, y).solution
app = lambda W, x: torch.cat([x, torch.ones(len(x), 1)], 1) @ W
r2 = lambda yh, y: float(1 - (yh - y).pow(2).sum() / (y - y.mean(0)).pow(2).sum())
W_pl = fit(cp[tr], cl[tr]); W_lp = fit(cl[tr], cp[tr])                       # plain -> lenloss, lenloss -> plain
chk = {"env": env, "plain": PLAIN, "lenloss": LL, "n_pairs": n, "queue_plain": list(qp.shape), "queue_lenloss": list(ql.shape)}
for nm, W, x, y in (("plain_to_lenloss", W_pl, cp, cl), ("lenloss_to_plain", W_lp, cl, cp)):
    chk[f"r2_{nm}"] = {"all": round(r2(app(W, x[te]), y[te]), 4), **{f"len{k}": round(r2(app(W, x[te][lf[te] == k]), y[te][lf[te] == k]), 4) for k in (1, 2)}}
stats = lambda x: (x.mean(0), x.std(0, unbiased=False), torch.quantile(x, 0.98, 0) - torch.quantile(x, 0.02, 0))
def cmp(a, b):                                                                    # a vs reference b: mean shift in b's std units, std ratio, box ratio (per dim)
    (ma, sa, ba), (mb, sb, bb) = stats(a), stats(b); f = lambda v: [round(float(x), 3) for x in v]
    return {"mean_shift_sd": f((ma - mb) / sb), "std_ratio": f(sa / sb), "box_ratio": f(ba / bb)}
chk["roundtrip_lenloss_len2_mapped_vs_plain_queue"] = cmp(app(W_lp, l2codes), qp)       # should be ~ (0, 1, 1) if the map is faithful
xin, xout = app(W_pl, qp), app(W_lp, ql)
chk["xin_vs_lenloss_own_queue"] = cmp(xin, ql); chk["xout_vs_plain_own_queue"] = cmp(xout, qp)
lq2 = f"{H}/ckpts/{env}/{LL}/seed42/len2_queue.pt"
if os.path.exists(lq2): chk["xin_vs_lenloss_len2_queue(q2 runs)"] = cmp(xin, torch.load(lq2, weights_only=False)["codes"].float())
torch.save({"codes": xin, "arm": LL, "source": f"{PLAIN} queue mapped into {LL} codes (linear, length 1-2 pairs)", "check": chk}, f"{OUT}/{env}_xin.pt")
torch.save({"codes": xout, "arm": PLAIN, "source": f"{LL} queue mapped into {PLAIN} codes (linear, length 1-2 pairs)", "check": chk}, f"{OUT}/{env}_xout.pt")
json.dump(chk, open(f"{OUT}/{env}_xswap_check.json", "w"), indent=1); print(json.dumps(chk), flush=True); print("saved", env, tuple(xin.shape), tuple(xout.shape), flush=True)
