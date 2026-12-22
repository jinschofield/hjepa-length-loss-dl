#!/bin/bash
#SBATCH --account=torch_pr_1492_general
#SBATCH --job-name=sp_nuis
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=/scratch/js16012/tmp/bypass/stitchpos/logs/%x_%j.out
export PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8
P=/scratch/js16012/envs/hjepa/bin/python; cd /scratch/js16012/tmp/bypass/stitchpos; SECONDS=0
for k in gauss walk; do for d in 768 1536; do $P build_nuis_cache.py $k $d 2>&1 | grep -E "NUIS|rror|Trace|Killed" | cut -c1-300; done; done
# wrapper check on CPU: a podreg head (384-d) cannot take 1536-d input, so only the augmentation path is exercised
$P -c "
import sys; sys.path.insert(0, '.'); import torch, nuis_lib as L
w = L.NuisWrap(torch.nn.Identity(), 8, 0.5, 1042); x = torch.randn(2, 3, 4, requires_grad=True); a = w._aug(x); b = w._aug(x)
print('WRAPOK', tuple(a.shape), bool((a[..., :4] == x).all()), bool((a[..., 4:] != b[..., 4:]).any()), round(float(a[..., 4:].std()), 2))"
echo "elapsed=${SECONDS}s"
