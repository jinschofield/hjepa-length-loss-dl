#!/bin/bash
#SBATCH --account=torch_pr_1492_general
#SBATCH --partition=l40s_public
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=07:59:00
#SBATCH --requeue
#SBATCH --job-name=sp_eval
#SBATCH --output=/scratch/js16012/tmp/bypass/stitchpos/logs/%x_%A_%a.out
# Dec 16: copy of podist/pack_eval_pod_dec13.sbatch for the stitched-positives heads. Array task i reads line i of $TASKS:
#   "VAR ENV FULL EVALCFG TAG OV"  (TAG - = EVALCFG, OV - = none). Result dir: results/<twin>/<TAG>_dc_<VAR>/p<seed>. Three planner
# seeds on ONE GPU; finished seeds are skipped after a requeue. The head has kind podreg (architecture unchanged).
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONUNBUFFERED=1
export MUJOCO_EGL_DEVICE_ID=${CUDA_VISIBLE_DEVICES%%,*}
read -r VAR ENV FULL EVALCFG TAG OV HROOT <<< "$(sed -n "${SLURM_ARRAY_TASK_ID}p" ${TASKS:?})"; [ "$TAG" = - ] && TAG=$EVALCFG; [ "$OV" = - ] && OV=""
H=$HJEPA_HOME; R=/scratch/js16012/H-JEPA_official; T=${FULL:?}_fd2; POLICY=$H/ckpts/${ENV:?}/$T/seed42/${T}_object.ckpt
export DISTCOST=${HROOT:-$H/distheads/$ENV/s42}/$VAR/head.pt DISTCOST_KIND= DISTCOST_W=1 DISTCOST_POW=2 DISTCOST_LIB=${LIB:-/scratch/js16012/baselines/distance/heads.py}
echo "node $(hostname -s) restart ${SLURM_RESTART_COUNT:-0} | $VAR $ENV $FULL $EVALCFG $TAG $OV"
[ -f $DISTCOST ] || { echo "no head $DISTCOST"; exit 4; }; grep -q DISTCOST $R/h_jepa/hierarchical_solver.py || { echo "solver not patched"; exit 6; }; [ -f $POLICY ] || { echo "no twin $T"; exit 5; }
cd $R/h_jepa; SECONDS=0; rc=0; pids=""
for s in ${PSEEDS:-42 43 44}; do o=$H/results/$T/${TAG}_dc_${VAR}/p$s; [ -f $o/metrics.yaml ] && { echo "done: p$s"; continue; }; mkdir -p $o
  ( export NUIS_SEED=$((1000 + s)); for attempt in 1 2 3; do /scratch/js16012/envs/hjepa/bin/python eval.py --config-name ${EVALCFG:?} policy=$POLICY seed=$s output.dir=$o ${OV//,/ } 2>&1 | grep --line-buffered -v -i "warn\|deprecat" | grep --line-buffered -E "success_rate|distance cost|distance head|nuisance wrapper|rror|Traceback|[Aa]bort|Killed|CUDA|EGL" | sed -u "s/^/[$VAR p$s] /" | cut -c1-260; r=${PIPESTATUS[0]}; [ $r -ne 134 ] && break; done; exit $r ) & pids="$pids $!"
done
for p in $pids; do wait $p || rc=1; done
echo "rc=$rc elapsed=${SECONDS}s"; exit $rc
