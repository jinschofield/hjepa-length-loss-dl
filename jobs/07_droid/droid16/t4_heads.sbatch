#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=14
#SBATCH --mem=120G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/js16012/tmp/bypass/droid16/logs/%x_%j.out
# Dec 16 droid16 Task 4a: heads on the planner's own level-2 latents (plain model MODELS, training split only), then the load / hash / gradient check.
source /scratch/js16012/tmp/bypass/droid16/common.sh; export OMP_NUM_THREADS=2; [ -f $D/SMOKE_OK ] || { echo "no smoke pass"; exit 3; }
SECONDS=0; rc=0; gpumon; mon=$MON; cd $R/h_jepa
for M in ${MODELS:?}; do O=$D/plan/heads/$M; mkdir -p $O; pids=""
  for k in ${KINDS:-qrl crl t2g podreg hilp}; do [ -f $O/${k}_s42.json ] && continue
    ( $P $D/code/train_droid_ood.py --kind $k --rep l2 --steps 50000 --seed 42 --out $O/${k}_s42 --max_minutes 215 --train_cache $D/plan/cache/${M}_train.pt --val_cache $D/plan/cache/${M}_val.pt 2>&1 | eval $FLT | sed -u "s/^/[$M $k] /" | cut -c1-600 ) & pids="$pids $!"; done
  for p in $pids; do wait $p; done
  for k in ${KINDS:-qrl crl t2g podreg hilp}; do CUDA_VISIBLE_DEVICES= $P $D/code/check_head.py $O/${k}_s42.pt $(obj ${M}_fd3) 2>&1 | grep -E "HEAD OK|rror|Trace" || rc=1; done; echo "done $M at ${SECONDS}s"; done
kill $mon 2>/dev/null; echo "rc=$rc elapsed=${SECONDS}s"; exit $rc
