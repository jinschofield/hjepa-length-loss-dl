#!/bin/bash
#SBATCH --account=torch_pr_1492_general
#SBATCH --partition=l40s_public
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=120G
#SBATCH --time=06:30:00
#SBATCH --requeue
#SBATCH --job-name=sp_t1
#SBATCH --output=/scratch/js16012/tmp/bypass/stitchpos/logs/%x_%j.out
# Dec 17 (T1): one nuisance setting KD (gauss768 | gauss1536 | walk768 | walk1536). Mining in the augmented input, then 4 heads on ONE GPU:
# qrl, podreg (baselines/distance/train_heads.py unchanged), sp_fair (stitched, neighbours mined in the augmented input), sp_wm (stitched,
# neighbours of the clean level-2 latent). Idempotent per head. SMOKE=1 (CPU): tiny heads on the _smoke cache.
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1
P=/scratch/js16012/envs/hjepa/bin/python; H=$HJEPA_HOME; D=/scratch/js16012/tmp/bypass/stitchpos; C=/scratch/js16012/baselines/distance; KD=${KD:?}; SM=${SMOKE:+_smoke}
TR=$H/l3cache/dist_ant_s42_l2z_${KD}${SM}_train.pt; VA=$H/l3cache/dist_ant_s42_l2z_${KD}_val.pt; HR=$H/distheads/ant_nuis${SM}/$KD; mkdir -p $HR; cd $D; SECONDS=0
CLEAN=$H/distheads/ant/s42/stitch_pairs/pairs_l2.pt; [ -n "$SMOKE" ] && CLEAN=$D/smoke/pairs_l2.pt; DEVA=""; [ -n "$SMOKE" ] && DEVA="--device cpu --smoke"
echo "node $(hostname -s) restart ${SLURM_RESTART_COUNT:-0} $KD"; [ -f $TR ] || { echo "no cache $TR"; exit 4; }
[ -f $HR/pairs_fair.pt ] || $P $D/mine_pairs.py --space l2 --cache $TR --out $HR/pairs_fair.pt ${SMOKE:+--max_episodes 300 --device cpu --dchunk 6000} 2>&1 | grep -E "MINED|GPUMEM|rror|Trace|Killed" | cut -c1-3000
[ -f $HR/pairs_fair.pt ] || { echo "BLOCKED: no fair pairs"; exit 4; }; echo "mining done at ${SECONDS}s"
pids=""
for k in qrl podreg sp_fair sp_wm; do o=$HR/$k/head.pt; [ -f $o ] && { echo "done: $k"; continue; }; mkdir -p $HR/$k
  case $k in qrl|podreg) cmd="$C/train_heads.py --kind $k --max_minutes 340";; sp_fair) cmd="$D/train_stitch.py --loss exp --pairs $HR/pairs_fair.pt --thr q50 --variant ${KD}_sp_fair --max_minutes 340";;
    sp_wm) cmd="$D/train_stitch.py --loss exp --pairs $CLEAN --thr q50 --other_cache_pairs --variant ${KD}_sp_wm --max_minutes 340";; esac
  ( OMP_NUM_THREADS=2 $P $cmd --cache $TR --val_cache $VA --out $o $DEVA >> $HR/$k/train.log 2>&1; r=$?; grep -E "^(HEAD|RESUMED|VAL|SAVED)|time cap|rror|Trace" $HR/$k/train.log | sed "s/^/[$KD $k] /" | cut -c1-500; exit $r ) & pids="$pids $!"
  [ -n "$SMOKE" ] && wait $!; done
rc=0; for p in $pids; do wait $p || rc=1; done
if [ -n "$SMOKE" ]; then for k in qrl sp_fair; do NUIS_SEED=1042 $P -c "
import importlib.util as u, torch
sp = u.spec_from_file_location('_distheads', '$D/nuis_lib.py'); m = u.module_from_spec(sp); sp.loader.exec_module(m)
h, ck = m.load_head('$HR/$k/head.pt', kind=None); h.to('cpu'); x = torch.randn(2, 5, 384, requires_grad=True); g = torch.randn(2, 1, 384)
d = h.distance(x, g.expand_as(x)) ** 2; d.sum().backward(); print('WRAPHOOKOK', '$k', ck['kind'], ck['din'], tuple(d.shape), float(x.grad.abs().sum()) > 0)" 2>&1 | grep -v -i warn | tail -2; done
  a=""; for k in qrl podreg sp_fair sp_wm; do a="$a $k=$HR/$k/head.pt"; done; $P crosscheck.py --val $VA --n 4000 --out $HR/cross.json $a 2>&1 | grep -E "CROSS|rror|Trace" | cut -c1-300; fi
echo "rc=$rc elapsed=${SECONDS}s"; exit $rc
