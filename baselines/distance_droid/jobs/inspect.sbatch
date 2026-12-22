#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=cs,cpu_short
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:40:00
#SBATCH --output=/scratch/js16012/baselines/distance_droid/logs/%x_%j.out
export OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES= PYTHONUNBUFFERED=1
cd /scratch/js16012/H-JEPA_official/h_jepa
/scratch/js16012/envs/hjepa/bin/python - <<'PY'
import torch, numpy as np
for p in ["/scratch/js16012/hjepa_home/l3cache/droid_l1_val.pt","/scratch/js16012/hjepa_home/l3cache/droid_l1_train.pt"]:
    d=torch.load(p,map_location="cpu",weights_only=False)
    print(p, {k:(getattr(v,'shape',None) or len(v), getattr(v,'dtype',None)) for k,v in d.items() if k!='eps'} if isinstance(d,dict) else type(d))
    print(" keys", list(d.keys()))
    T=np.asarray(d["T2"]); print(" eps",len(T),"T min/med/mean/p95/max",T.min(),np.median(T),T.mean(),np.percentile(T,95),T.max())
    e=d["emb"][:200000].float(); print(" emb norm med", e.norm(dim=-1).median().item(), "per-dim sd mean", e.std(0).mean().item())
    s=torch.linalg.svdvals(e-e.mean(0)); v=s**2; c=v.cumsum(0)/v.sum(); print(" PCA var share at 8/16/32/64/128/256:", [round(c[i-1].item(),3) for i in (8,16,32,64,128,256)], "partic. ratio", (v.sum()**2/(v**2).sum()).item())
m=torch.load("/scratch/js16012/hjepa_home/ckpts/droid/droid_hjepa_l2/seed1/droid_hjepa_l2_object.ckpt",map_location="cpu",weights_only=False)
print("levels", m.num_levels)
j2=m.get_level(2); print("L2 stride/window", getattr(j2,'temporal_stride',None), getattr(j2,'temporal_window_size',None)); print(j2.encoder)
j1=m.get_level(1); print(type(j1.encoder).__name__)
try:
    x=torch.load("/scratch/js16012/hjepa_home/l3cache/droid_l1_val.pt",weights_only=False)["emb"][:16].float()[:,None]
    o=j2.encoder.encode_info({"x":x},key="x")["embed"]; print("L2 window-1 encode ok", o.shape)
except Exception as ex: print("L2 window-1 encode failed", repr(ex))
PY
