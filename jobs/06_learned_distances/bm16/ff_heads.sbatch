#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --job-name=bm16_ff_heads
#SBATCH --output=/scratch/js16012/tmp/bypass/bm16/logs/%x_%j.out
# Dec 17: T2G heads for the FourRoom training seeds 43/44 (both and plain), on each model's own training-split level-2 latents
# (l3cache/fourroom_l1_train.pt; the validation split only scores). Recipe of the seed-42 heads (t2g/train.sbatch): --t2g_clip 24, 5 epochs. CPU.
# SMOKE=1: 30 episodes, tiny head, one model, output under bm16/smoke; then one CPU task of each replace-mode cell.
D=/scratch/js16012/tmp/bypass/bm16; source $D/common.sh; export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=16 MKL_NUM_THREADS=16; SECONDS=0; rc=0
SM=${SMOKE:+_smoke}; [ -n "${SMOKE:-}" ] && export HR=$D/smoke
MODELS="fourroom_l2o_fact_uni_resid_ts43 fourroom_l2o_fact_uni_resid_ts44 fourroom_l2o_fixed2_ts43 fourroom_l2o_fixed2_ts44"; [ -n "${SMOKE:-}" ] && MODELS=fourroom_l2o_fixed2_ts43
for m in $MODELS; do dcell $m t2g; tw=$H/ckpts/fourroom/${m}_fd2/seed42/${m}_fd2_object.ckpt
  [ -f $HEAD ] && [ -z "${SMOKE:-}" ] && { echo "done: $m"; continue; }; mkdir -p $(dirname $HEAD)
  for sp in train val; do out=$H/l3cache/t2g_${m}_l2z${SM}_$sp.pt; [ -f $out ] && continue
    ( cd $SNAP && $P build_cache.py --model $H/ckpts/fourroom/$m/seed42/${m}_object.ckpt --twin $tw --l1 $H/l3cache/fourroom_l1_$sp.pt --out $out ${SMOKE:+--max_episodes 30} --device cpu 2>&1 | grep -E "ENC|saved|rror|Trace|Killed" | cut -c1-300 )
    [ -f $out ] || { echo "BLOCKED: cache $out not written"; exit 4; }; done
  ( cd $T2G; $P train_heads.py --kind t2g --cache $H/l3cache/t2g_${m}_l2z${SM}_train.pt --val_cache $H/l3cache/t2g_${m}_l2z${SM}_val.pt --out $HEAD --t2g_clip 24 --device cpu ${SMOKE:+--smoke} > $(dirname $HEAD)/train.log 2>&1 )
  grep -E "^(HEAD|VAL|SAVED)|rror|Trace" $(dirname $HEAD)/train.log | sed "s/^/[$m] /" | cut -c1-260
  [ -f $HEAD ] && enccheck $HEAD $tw || { echo "FAILED: $m"; rc=1; }; echo "$m at ${SECONDS}s"
done
if [ -n "${SMOKE:-}" ] && [ $rc = 0 ]; then unset HR; export HJEPA_MUJOCO_GL=osmesa MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa SDL_VIDEODRIVER=dummy HJEPA_DEVICE=cpu
  export LD_LIBRARY_PATH=/scratch/js16012/tmp/osmesa_shim:/scratch/js16012/tmp/libgl_shim:$LD_LIBRARY_PATH; cd $R/h_jepa
  for spec in "fourroom_l2o_fact_uni_resid 1" "fourroom_l2o_fact_uni_resid 2" "fourroom_l2o_fixed2 1"; do set -- $spec; m=$1; dcell $m qrl; tw=$H/ckpts/fourroom/${m}_fd2/seed42/${m}_fd2_object.ckpt
    enccheck $HEAD $tw || { rc=1; continue; }; o=$D/smoke_ff/${m}_rp$2; rm -rf $o
    DISTCOST=$HEAD DISTCOST_KIND=qrl DISTCOST_W=1 DISTCOST_POW=$2 DISTCOST_ONLY=1 DISTCOST_LIB=$LIB $P eval.py --config-name fourroom_l2_seg policy=$tw seed=42 output.dir=$o $FAR eval.eval_budget=50 eval.num_eval=1 solver.solvers.level1.device=cpu solver.solvers.level2.device=cpu 2>&1 | grep -v -i "warn\|deprecat" | grep -E "success_rate|distance cost|rror|Traceback|Killed" | cut -c1-260
    [ -f $o/metrics.yaml ] && echo "EVAL SMOKE OK $m pow $2 at ${SECONDS}s" || { echo "EVAL SMOKE FAIL $m pow $2"; rc=1; }; done
  [ $rc = 0 ] && date > $D/SMOKE_OK_ff; fi
echo "rc=$rc elapsed=${SECONDS}s"; exit $rc
