#!/bin/bash
#SBATCH --account=torch_pr_1492_general
#SBATCH --job-name=sp_smoke
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/js16012/tmp/bypass/stitchpos/logs/%x_%j.out
# Dec 16: CPU smoke of the stitched-positives pipeline on 300 training episodes: mining in l2 / l1 / rand, tiny heads for each loss,
# hook-path load, cross-episode check. Smoke outputs live in stitchpos/smoke and are never used for results.
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=
P=/scratch/js16012/envs/hjepa/bin/python; H=$HJEPA_HOME; D=/scratch/js16012/tmp/bypass/stitchpos; SM=$D/smoke; mkdir -p $SM; cd $D; SECONDS=0
TR=$H/l3cache/dist_ant_s42_l2z_train.pt; VA=$H/l3cache/dist_ant_s42_l2z_val.pt; F="rror|Trace|Killed|assert"
$P mine_pairs.py --space l2 --cache $TR --out $SM/pairs_l2.pt --max_episodes 300 --device cpu --dchunk 6000 2>&1 | grep -E "MINED|$F" | cut -c1-3000
$P mine_pairs.py --space l1 --cache $TR --out $SM/pairs_l1.pt --match $SM/pairs_l2.pt --max_episodes 300 --device cpu --dchunk 6000 2>&1 | grep -E "MINED|$F" | cut -c1-3000
$P mine_pairs.py --space rand --cache $TR --out $SM/pairs_rand.pt --match $SM/pairs_l2.pt --max_episodes 300 --device cpu 2>&1 | grep -E "MINED|$F" | cut -c1-2000
for v in "reg l2 q90" "exp l2 q50" "exp rand q90" "exp none none" "reg l1 q90"; do set -- $v; o=$SM/h_$1_$2_$3/head.pt
  $P train_stitch.py --cache $TR --val_cache $VA --out $o --loss $1 $([ $2 != none ] && echo "--pairs $SM/pairs_$2.pt --thr $3") --variant "$1_$2_$3" --smoke --device cpu 2>&1 | grep -E "^(HEAD|STEP|VAL|SAVED)|$F" | cut -c1-400
  $P -c "
import importlib.util as u, torch
sp = u.spec_from_file_location('_distheads', '/scratch/js16012/baselines/distance/heads.py'); m = u.module_from_spec(sp); sp.loader.exec_module(m)
h, ck = m.load_head('$o', kind='podreg'); x = torch.randn(2, 5, ck['din'], requires_grad=True); g = torch.randn(2, 1, ck['din'])
d = h.distance(x, g.expand_as(x)) ** 2; d.sum().backward(); print('HOOKOK', ck['variant'], tuple(d.shape), float(x.grad.abs().sum()) > 0)" 2>&1 | grep -v -i warn | tail -2
done
$P crosscheck.py --out $SM/cross.json --n 4000 smoke=$SM/h_reg_l2_q90/head.pt podreg=$H/distheads/ant/s42/podreg/head.pt qrl=$H/distheads/ant/s42/qrl/head.pt 2>&1 | grep -E "CROSS|missing|$F" | cut -c1-600
echo "elapsed=${SECONDS}s"
