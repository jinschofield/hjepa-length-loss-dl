"""Dec 13 CPU unit test of the --tdist_weight term in train_l3.py.
1. pair sampler: both states in one trajectory, k in range, log-uniform coverage.
2. loss on a toy encoder: zero when d = c*k exactly (any c), positive otherwise; gradient reaches the encoder.
3. real trained level-2 encoders (plain fixed2, AntMaze and FourRoom): term value, val geometry, gradient only into the encoder,
   and 300 Adam steps on the term alone (lr 1e-4) move the geometry toward the diagonal."""
import os, sys, types, torch, numpy as np
sys.path.insert(0, "/scratch/js16012/H-JEPA_official/h_jepa")
from train_l3 import Cache, tdist_pairs, tdist_loss, tdist_geometry
torch.manual_seed(0); H = os.environ["HJEPA_HOME"]
a = types.SimpleNamespace(tdist_pairs=512, tdist_kmin=1, tdist_kmax=0, tdist_delta=0.5)

# 1. sampler on a fake cache
c = types.SimpleNamespace(eps=[0, 1, 2], off={0: 0, 1: 10, 2: 15}, T2={0: 10, 1: 5, 2: 40}, device="cpu")
c.emb = torch.arange(55, dtype=torch.float32)[:, None].repeat(1, 3)
g = torch.Generator(); g.manual_seed(0); i0, i1, k = tdist_pairs(c, 20000, g)
ep_of = lambda i: torch.bucketize(i, torch.tensor([10, 15]), right=True)
assert (ep_of(i0) == ep_of(i1)).all(), "pair crosses trajectories"
assert ((i1 - i0) == k).all() and (k >= 1).all()
for e, (o, T) in enumerate([(0, 10), (10, 5), (15, 40)]):
    s = ep_of(i0) == e; assert (k[s] <= T - 1).all() and (i1[s] < o + T).all() and (i0[s] >= o).all()
s2 = ep_of(i0) == 2; h = torch.bincount(k[s2], minlength=40)[1:].float()
print("1. sampler ok; ep 2 (T=40): share k<=4", float(h[:4].sum() / h.sum()), "share k>=20", float(h[19:].sum() / h.sum()), "(log-uniform: ~0.36 / ~0.18)")

# 2. toy encoder: identity on a 1-d path coordinate
class Enc(torch.nn.Module):
    def __init__(s, f): super().__init__(); s.f = f
    def encode_info(s, d, key): return {"embed": s.f(d[key])}
j = types.SimpleNamespace(encoder=Enc(lambda x: 3.7 * x))
l, st = tdist_loss(j, c, a, g); print("2a. d = 3.7 k exactly: loss", float(l), "(expect ~0)"); assert float(l) < 1e-6
j = types.SimpleNamespace(encoder=Enc(lambda x: torch.tanh(x / 3)))
l, st = tdist_loss(j, c, a, g); print("2b. saturating d: loss", float(l), {k_: float(v) for k_, v in st.items()}); assert float(l) > 1e-3
W = torch.nn.Parameter(torch.eye(3)); j = types.SimpleNamespace(encoder=Enc(lambda x: torch.tanh(x @ W / 3)))
l, _ = tdist_loss(j, c, a, g); l.backward(); print("2c. grad norm into encoder", float(W.grad.norm())); assert float(W.grad.norm()) > 0

# 3. real models
for env, cache_v, arm in [("fourroom", "fourroom_l1_val.pt", "fourroom_l2o_fixed2"), ("ant", "l1_val.pt", "l2o_fixed2")]:
    vc = Cache(f"{H}/l3cache/{cache_v}", "cpu"); Ts = np.array(list(vc.T2.values()))
    print(f"\n3. {env}: val cache {len(vc.eps)} eps, T min/median/max {Ts.min()}/{int(np.median(Ts))}/{Ts.max()}", flush=True)
    m = torch.load(f"{H}/ckpts/{env}/{arm}/seed42/{arm}_object.ckpt", map_location="cpu", weights_only=False); j = m.get_level(2).float()
    for p in m.parameters(): p.requires_grad_(False)
    for p in j.encoder.parameters(): p.requires_grad_(True)
    j.eval(); geo0 = tdist_geometry(j, vc, a, n=8000); print("   geometry before", {k_: round(v, 3) for k_, v in geo0.items()}, flush=True)
    j.train(); l, st = tdist_loss(j, vc, a, g); l.backward()
    gn = {n_: float(p.grad.norm()) for n_, p in j.named_parameters() if p.grad is not None}
    print("   term", round(float(l), 4), {k_: round(float(v), 3) for k_, v in st.items()}, "| params with grad:", len(gn), "all in encoder:", all(n_.startswith("encoder.") for n_ in gn), flush=True)
    assert all(n_.startswith("encoder.") for n_ in gn) and len(gn) > 0
    opt = torch.optim.Adam([p for p in j.encoder.parameters()], lr=1e-4)
    for it in range(300):
        opt.zero_grad(); l, st = tdist_loss(j, vc, a, g); l.backward(); opt.step()
        if it % 100 == 0: print("   it", it, round(float(l), 4), round(float(st["td_spear"]), 3), flush=True)
    j.eval(); geo1 = tdist_geometry(j, vc, a, n=8000); print("   geometry after 300 steps", {k_: round(v, 3) for k_, v in geo1.items()}, flush=True)
    del m, vc
print("ALL OK")
