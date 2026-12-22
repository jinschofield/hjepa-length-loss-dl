#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=cs,cpu_short
#SBATCH --job-name=pod_smoke
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
# Dec 13: positive-only distance heads. Unit tests (old + new), then smoke caches (30 episodes) and tiny heads for podreg/podsig/qrl on
# AntMaze s42 and FourRoom s42, all on CPU. Smoke outputs carry _smoke and are never used for results.
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=
P=/scratch/js16012/envs/hjepa/bin/python; H=$HJEPA_HOME; C=/scratch/js16012/baselines/distance; SM=/scratch/js16012/tmp/bypass/podist/smoke
cd $C; SECONDS=0
$P tests/test_heads.py 2>&1 | grep -v -i warn | tail -12; echo "old tests rc=${PIPESTATUS[0]}"
$P tests/test_pod.py 2>&1 | grep -v -i warn | tail -12; echo "pod tests rc=${PIPESTATUS[0]}"
mkdir -p $SM
for e in ant fourroom; do
  case $e in ant) M=l2o_fixed2; D=ant; L=$H/l3cache/l1;; fourroom) M=fourroom_l2o_fixed2; D=fourroom; L=$H/l3cache/fourroom_l1;; esac
  for sp in train val; do $P build_cache.py --model $H/ckpts/$D/$M/seed42/${M}_object.ckpt --twin $H/ckpts/$D/${M}_fd2/seed42/${M}_fd2_object.ckpt --l1 ${L}_$sp.pt --out $SM/${e}_$sp.pt --max_episodes 30 --device cpu 2>&1 | grep -E "ENC|saved|rror|Trace" | cut -c1-300; done
  for k in podreg podsig qrl; do $P train_heads.py --kind $k --cache $SM/${e}_train.pt --val_cache $SM/${e}_val.pt --out $SM/$e/$k/head.pt --smoke --device cpu 2>&1 | grep -E "^(HEAD|STEP|VAL|SAVED)|rror|Trace" | cut -c1-500; done
  # hook-path check: load each smoke head through load_head exactly as the planner hook does, distance on (B, S, D) with grad to inputs
  for k in podreg podsig; do $P -c "
import importlib.util as u, torch, sys
sp = u.spec_from_file_location('_distheads', '$C/heads.py'); m = u.module_from_spec(sp); sp.loader.exec_module(m)
h, ck = m.load_head('$SM/$e/$k/head.pt', kind='$k'); x = torch.randn(2, 5, ck['din'], requires_grad=True); g = torch.randn(2, 1, ck['din'])
d = h.distance(x, g.expand_as(x)) ** 2; d.sum().backward(); print('HOOKOK', '$e', '$k', tuple(d.shape), float(x.grad.abs().sum()) > 0)
" 2>&1 | grep -v -i warn | tail -2; done
done
echo "rc=0 elapsed=${SECONDS}s"
