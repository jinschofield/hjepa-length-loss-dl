#!/bin/bash
#SBATCH --account=torch_pr_1492_general
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --job-name=d16_smoke
#SBATCH --output=/scratch/js16012/tmp/bypass/droid16/logs/%x_%j.out
# Dec 16 droid16 CPU job: (1) held-out-lab caches (real), (2) planner level-2 caches of the plain models (real, with the twin hash check),
# (3) smoke of every new job kind on CPU: tiny heads on the real caches, HILP in the Task 2 script, and loading through load_head as the planner hook does.
# The DROID planner itself needs CUDA (droid_eval.py calls .cuda()); it gets a 1-clip smoke at the start of its GPU job.
source /scratch/js16012/tmp/bypass/droid16/common.sh; export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=16; SECONDS=0; rc=0; rm -f $D/SMOKE_OK; S=$D/smoke; rm -rf $S; mkdir -p $S
[ -f $D/ood/cache/split.json ] || $P $D/code/build_ood.py $D/ood/cache 2>&1 | grep -v -i warn || rc=1
[ -f $D/ood/cache/split.json ] || { echo "no split"; exit 1; }; echo "ood caches at ${SECONDS}s"
cd $R/h_jepa; mkdir -p $D/plan/cache
for M in ${PLAIN:-droid_l2o_fixed3_idm droid_l2o_fixed3_idm_ts43 droid_l2o_fixed3_idm_ts44}; do for sp in val train; do o=$D/plan/cache/${M}_$sp.pt
  [ -f $o ] || $P $BC --model $(obj $M) --twin $(obj ${M}_fd3) --l1 $H/l3cache/droid_l1_$sp.pt --out $o --device cpu 2>&1 | grep -v -i "warn\|deprecat" | tail -3; [ -f $o ] || rc=1; done; done; echo "plan caches at ${SECONDS}s"
cd $DD/code
$P train_droid.py --kind hilp --rep hist4 --out $S/t2_hilp --smoke --device cpu 2>&1 | eval $FLT; [ -f $S/t2_hilp.json ] || rc=1
C=$D/ood/cache
for k in l2 qrl crl t2g podreg podsig hilp; do $P $D/code/train_droid_ood.py --kind $k --rep full --out $S/ood_$k --smoke --device cpu --train_cache $C/l1_train.pt --val_cache $C/l1_idval.pt --extra_val ood=$C/l1_oodval.pt --extra_val v64id=$C/l1_val64id.pt --extra_val v64ood=$C/l1_val64ood.pt 2>&1 | eval $FLT | cut -c1-260; [ -f $S/ood_$k.json ] || rc=1; done
$P $D/code/train_droid_ood.py --kind podreg --rep l2 --out $S/ood_l2view --smoke --device cpu --train_cache $C/l2_train.pt --val_cache $C/l2_idval.pt --extra_val ood=$C/l2_oodval.pt 2>&1 | eval $FLT | cut -c1-260; [ -f $S/ood_l2view.json ] || rc=1
M=droid_l2o_fixed3_idm
for k in qrl crl t2g podreg hilp; do $P $D/code/train_droid_ood.py --kind $k --rep l2 --out $S/plan_$k --smoke --device cpu --train_cache $D/plan/cache/${M}_train.pt --val_cache $D/plan/cache/${M}_val.pt 2>&1 | eval $FLT | cut -c1-260
  $P $D/code/check_head.py $S/plan_$k.pt $(obj ${M}_fd3) 2>&1 | grep -E "HEAD OK|rror|Trace" || rc=1; done
echo "rc=$rc elapsed=${SECONDS}s"; [ $rc -eq 0 ] && date > $D/SMOKE_OK; exit $rc
