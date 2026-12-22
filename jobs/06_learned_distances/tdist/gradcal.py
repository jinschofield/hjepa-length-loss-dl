"""Dec 13 weight calibration: encoder-gradient norms of the prediction loss, the weighted SIGReg term and the tdist term
at the trained plain fixed2 checkpoints (train mode, 20 batches of 128 windows / 256 pairs)."""
import os, sys, types, torch
sys.path.insert(0, "/scratch/js16012/H-JEPA_official/h_jepa")
from train_l3 import Cache, tdist_loss, table_items, segment_states_and_actions
from segmentation import BoundaryTable
from torch.nn import functional as F
H = os.environ["HJEPA_HOME"]; torch.manual_seed(0)
for env, cv, arm, sw in [("fourroom", "fourroom_l1_val.pt", "fourroom_l2o_fixed2", 0.18), ("ant", "l1_val.pt", "l2o_fixed2", 0.09)]:
    vc = Cache(f"{H}/l3cache/{cv}", "cpu"); m = torch.load(f"{H}/ckpts/{env}/{arm}/seed42/{arm}_object.ckpt", map_location="cpu", weights_only=False); j = m.get_level(2).float().train()
    from loss import SIGReg
    import inspect; print(inspect.signature(SIGReg.__init__))
    sig = SIGReg(); a = types.SimpleNamespace(tdist_pairs=256, tdist_kmin=1, tdist_kmax=0, tdist_delta=0.5)
    starts, lens = table_items(BoundaryTable.fixed({e: vc.T2[e] for e in vc.eps}, 2), vc, 7)
    enc = [p for p in j.encoder.parameters()]; g = torch.Generator(); g.manual_seed(0); acc = {"pred": 0., "sig": 0., "td": 0.}
    for b in range(20):
        sel = torch.randint(len(starts), (128,)); emb, act = vc.span(starts[sel], 7)
        h, c, lat = segment_states_and_actions(j, emb, act, lens[sel], 2)
        pred = j.predict(h[:, :3], c[:, :3]); pl = F.mse_loss(pred, h[:, 1:4]); sl = sw * sig(h.flatten(2).transpose(0, 1)); tl, _ = tdist_loss(j, vc, a, g)
        for k, L in (("pred", pl), ("sig", sl), ("td", tl)):
            gr = torch.autograd.grad(L, enc, retain_graph=True, allow_unused=True); acc[k] += float(torch.sqrt(sum((x ** 2).sum() for x in gr if x is not None))) / 20
    print(env, "encoder grad norms:", {k: round(v, 4) for k, v in acc.items()}, "| td/pred", round(acc["td"] / acc["pred"], 2), "td/sig", round(acc["td"] / acc["sig"], 2), flush=True)
