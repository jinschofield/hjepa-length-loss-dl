#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=14
#SBATCH --mem=120G
#SBATCH --time=05:00:00
#SBATCH --output=/scratch/js16012/tmp/bypass/droid16/logs/%x_%j.out
# Dec 16 droid16 Task 3: heads fitted on the 9 training labs, scored on ID validation (val), held-out labs (ood) and the old 64 episodes split by lab. SEEDS.
source /scratch/js16012/tmp/bypass/droid16/common.sh; export OMP_NUM_THREADS=2; [ -f $D/SMOKE_OK ] || { echo "no smoke pass"; exit 3; }
C=$D/ood/cache; O=$D/ood/runs; SECONDS=0; rc=0; gpumon; mon=$MON
for s in ${SEEDS:?}; do for rep in ${REPS:-full l2}; do v=l1; [ $rep = l2 ] && v=l2; mkdir -p $O/$rep; pids=""; KS="${KINDS:-qrl crl t2g podreg podsig hilp}"; [ $s = 42 ] && KS="l2 $KS"
  for k in $KS; do [ -f $O/$rep/${k}_s$s.json ] && continue
    ( $P $D/code/train_droid_ood.py --kind $k --rep $rep --steps 50000 --seed $s --out $O/$rep/${k}_s$s --max_minutes 215 --train_cache $C/${v}_train.pt --val_cache $C/${v}_idval.pt \
        --extra_val ood=$C/${v}_oodval.pt --extra_val v64id=$C/${v}_val64id.pt --extra_val v64ood=$C/${v}_val64ood.pt 2>&1 | eval $FLT | sed -u "s/^/[$rep $k s$s] /" | cut -c1-600 ) & pids="$pids $!"; done
  for p in $pids; do wait $p; done; for k in $KS; do [ -f $O/$rep/${k}_s$s.json ] || { echo "missing $rep $k s$s"; rc=1; }; done; echo "done $rep s$s at ${SECONDS}s"; done; done
kill $mon 2>/dev/null; echo "rc=$rc elapsed=${SECONDS}s"; exit $rc
