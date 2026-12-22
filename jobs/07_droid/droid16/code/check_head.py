"""Dec 16 (droid16, Task 4): load a head the way the planner hook does and check it against the planner's twin.
  python check_head.py <head.pt> <twin object ckpt> : encoder hash equal, input dim equal, distance() runs on (B, S, D) with gradient to the plan end."""
import importlib.util as ilu, sys, torch
sys.path.insert(0, "/scratch/js16012/baselines/distance"); sys.path.insert(0, "/scratch/js16012/H-JEPA_official/h_jepa"); import build_cache as B
sp = ilu.spec_from_file_location("_distheads", "/scratch/js16012/baselines/distance_droid/code/heads.py"); m = ilu.module_from_spec(sp); sp.loader.exec_module(m)
head, ck = m.load_head(sys.argv[1]); j = torch.load(sys.argv[2], map_location="cpu", weights_only=False).eval().get_level(2); have = B.enc_hash(j)
x = torch.randn(4, 1, ck["din"])[:, :1]; D2 = j.encoder.encode_info({"x": torch.randn(4, 1, 384)}, key="x")["embed"].shape[-1]
assert ck["enc_hash"] == have, f"head hash {ck['enc_hash']} vs twin {have}"; assert ck["din"] == D2, (ck["din"], D2)
end = torch.randn(1, 4, ck["din"], requires_grad=True); g = torch.randn(1, 1, ck["din"]); d = head.distance(end, g.expand_as(end)) ** 2; d.sum().backward()
assert d.shape == (1, 4) and torch.isfinite(d).all() and torch.isfinite(end.grad).all() and float(end.grad.abs().sum()) > 0
print(f"HEAD OK {ck['kind']} {sys.argv[1]} | hash {have} | din {ck['din']} | level-2 stride {getattr(j, 'temporal_stride', None)} window {getattr(j, 'temporal_window_size', None)} | d^2 {d.detach().flatten().tolist()}")
