"""Dec 13 (distance_droid): level-2 window-1 latents h_t = level2.encoder(z_t) of the authors' 2-level DROID model (droid_hjepa_l2 seed1,
the same model whose level 1 produced l3cache/droid_l1_*.pt) at EVERY level-1 step. Same call as baselines/distance/build_cache.py.
  python build_l2.py --l1 <droid_l1 cache> --out <out.pt>"""
import argparse, os, sys, time, numpy as np, torch
sys.path.insert(0, "/scratch/js16012/H-JEPA_official/h_jepa")
CK = "/scratch/js16012/hjepa_home/ckpts/droid/droid_hjepa_l2/seed1/droid_hjepa_l2_object.ckpt"
ap = argparse.ArgumentParser(); ap.add_argument("--l1", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
torch.set_grad_enabled(False); t0 = time.time()
j = torch.load(CK, map_location="cpu", weights_only=False).eval().get_level(2)
d = torch.load(a.l1, map_location="cpu", weights_only=False); emb = d["emb"]; zs = []
for c in range(0, emb.shape[0], 65536):
    x = emb[c:c + 65536].float()[:, None]; zs.append(j.encoder.encode_info({"x": x}, key="x")["embed"].reshape(x.shape[0], -1).half())
z = torch.cat(zs); assert z.shape[0] == int(d["offsets"][-1])
out = {"eps": d["eps"], "T": np.asarray(d["T2"]), "offsets": np.asarray(d["offsets"]), "z": z, "D": int(z.shape[1]), "enc_hash": "droid_hjepa_l2_seed1_L2", "l1_cache": a.l1}
torch.save(out, a.out + ".tmp"); os.replace(a.out + ".tmp", a.out)
print(f"saved {a.out}: {z.shape}, |z| median {float(z.float().norm(dim=-1).median()):.3f}, {time.time() - t0:.0f}s", flush=True)
