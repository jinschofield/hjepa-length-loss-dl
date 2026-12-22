#!/bin/bash
#SBATCH --account=torch_pr_1492_general
#SBATCH --job-name=sp_smoke2
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:40:00
#SBATCH --output=/scratch/js16012/tmp/bypass/stitchpos/logs/%x_%j.out
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=
P=/scratch/js16012/envs/hjepa/bin/python; H=$HJEPA_HOME; D=/scratch/js16012/tmp/bypass/stitchpos; SM=$D/smoke; cd $D
TR=$H/l3cache/dist_ant_s42_l2z_train.pt; VA=$H/l3cache/dist_ant_s42_l2z_val.pt
for v in "sig 1 l2" "sig 10 l2" "vic 1 l2" "vic 1 none"; do set -- $v; o=$SM/r_$1_$2_$3/head.pt
  $P train_stitch_reg.py --cache $TR --val_cache $VA --out $o --reg $1 --w $2 $([ $3 != none ] && echo "--pairs $SM/pairs_l2.pt --thr q50") --variant "r_$1_$2_$3" --smoke --device cpu 2>&1 | grep -E "^(HEAD|STEP|SAVED)|rror|Trace|Killed" | cut -c1-500
  $P -c "
import importlib.util as u, torch
sp = u.spec_from_file_location('_distheads', '/scratch/js16012/baselines/distance/heads.py'); m = u.module_from_spec(sp); sp.loader.exec_module(m)
h, ck = m.load_head('$o', kind=None); x = torch.randn(2, 5, ck['din'], requires_grad=True); g = torch.randn(2, 1, ck['din'])
d = h.distance(x, g.expand_as(x)) ** 2; d.sum().backward(); print('HOOKOK', ck['variant'], ck['kind'], tuple(d.shape), float(x.grad.abs().sum()) > 0)" 2>&1 | grep -v -i warn | tail -2
done
