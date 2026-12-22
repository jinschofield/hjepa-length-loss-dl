#!/bin/bash
#SBATCH --account=torch_pr_1492_general
#SBATCH --partition=l40s_public
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=100G
#SBATCH --time=06:30:00
#SBATCH --requeue
#SBATCH --job-name=sp_train
#SBATCH --output=/scratch/js16012/tmp/bypass/stitchpos/logs/%x_%j.out
# Dec 16: stitched positives. Optional mining stage (MINE = space list, e.g. "l2 l1 rand"; idempotent), then up to 3 heads on ONE GPU.
# UNITS = "name:loss:space:thr ..." (space none = within-episode pairs only). Idempotent per head; heads resume from head.pt.resume.
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1
P=/scratch/js16012/envs/hjepa/bin/python; H=$HJEPA_HOME; D=/scratch/js16012/tmp/bypass/stitchpos; E=${ENVN:-ant}; MAXMIN=${MAXMIN:-340}
HROOT=${HROOT:-$H/distheads/$E/s42}; TR=${TRC:-$H/l3cache/dist_${E}_s42_l2z_train.pt}; VA=${VAC:-$H/l3cache/dist_${E}_s42_l2z_val.pt}; PD=$HROOT/stitch_pairs; mkdir -p $PD; [ -f $TR ] && [ -f $VA ] || { echo "no cache $TR"; exit 4; }; cd $D; SECONDS=0
echo "node $(hostname -s) restart ${SLURM_RESTART_COUNT:-0}"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
for sp in $MINE; do o=$PD/pairs_$sp.pt; [ -f $o ] && { echo "pairs present: $o"; continue; }
  m=""; [ $sp != l2 ] && m="--match $PD/pairs_l2.pt"; [ $sp = pix ] && m="$m --pix $PD/pix_feats.pt"
  $P $D/mine_pairs.py --space $sp --cache $TR --out $o $m 2>&1 | grep -E "MINED|GPUMEM|rror|Trace|Killed" | cut -c1-4000
  [ -f $o ] || { echo "BLOCKED: $o not written"; exit 4; }; done
echo "mining done at ${SECONDS}s"
( while sleep 600; do nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader 2>/dev/null | sed 's/^/[gpu] /'; done ) & mon=$!
pids=""
for u in $UNITS; do IFS=: read -r name loss sp thr <<< "$u"; o=$HROOT/$name/head.pt
  [ -f $o ] && { echo "done: $u"; continue; }; mkdir -p $(dirname $o)
  ( pa=""; if [ $sp != none ]; then for i in $(seq 1 60); do [ -f $PD/pairs_$sp.pt ] && break; sleep 60; done; [ -f $PD/pairs_$sp.pt ] || { echo "[$u] no pairs file"; exit 4; }; pa="--pairs $PD/pairs_$sp.pt --thr $thr"; fi
    case $loss in sig*) cmd="$D/train_stitch_reg.py --reg sig --w ${loss#sig}";; vic) cmd="$D/train_stitch_reg.py --reg vic";; sv*) cmd="$D/train_stitch_reg.py --reg sv --w ${loss#sv}";; *) cmd="$D/train_stitch.py --loss $loss";; esac
    OMP_NUM_THREADS=2 $P $cmd --cache $TR --val_cache $VA --out $o $pa --variant $name --max_minutes $MAXMIN >> $(dirname $o)/train.log 2>&1; r=$?
    grep -E "^(HEAD|RESUMED|VAL|SAVED)|time cap|rror|Trace" $(dirname $o)/train.log | sed "s/^/[$u] /" | cut -c1-700; exit $r ) & pids="$pids $!"; done
rc=0; for p in $pids; do wait $p || rc=1; done; kill $mon 2>/dev/null
echo "rc=$rc elapsed=${SECONDS}s"; exit $rc
