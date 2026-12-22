#!/bin/bash
#SBATCH --account=torch_pr_1492_general
#SBATCH --partition=l40s_public,h200_public
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=03:59:00
#SBATCH --requeue
#SBATCH --output=/scratch/js16012/tmp/bypass/levelflat/logs/%x_%j.out
# Dec 17: Push-T planning with a pose read-out cost (copy of bypass/pack_eval_pc_dec11.sbatch; POSCOST hook unchanged).
# FULL (base model), PROBE (block | all), three planner seeds as three processes on ONE GPU.  Skips seeds whose metrics exist.
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONUNBUFFERED=1 SDL_VIDEODRIVER=dummy
export MUJOCO_EGL_DEVICE_ID=${CUDA_VISIBLE_DEVICES%%,*}
H=$HJEPA_HOME; R=/scratch/js16012/H-JEPA_official; ENV=pusht; EVALCFG=pusht_l2_seg; T=${FULL:?}_fd2; POLICY=$H/ckpts/$ENV/$T/seed42/${T}_object.ckpt; export POSCOST=$H/ckpts/$ENV/$FULL/seed42/pose_probe_${PROBE:?}.pt
[ -f $POSCOST ] || { echo "no read-out $POSCOST"; exit 4; }; [ -f $POLICY ] || { echo "no twin $T"; exit 5; }
tag=pose$PROBE; cd $R/h_jepa; SECONDS=0; rc=0; w=1; pids=""
for s in ${PSEEDS:-42 43 44}; do o=$H/results/$T/${EVALCFG}_${tag}$w/p$s; [ -f $o/metrics.yaml ] && { echo "done: p$s"; continue; }; mkdir -p $o
  ( for attempt in 1 2 3; do POSCOST_W=$w /scratch/js16012/envs/hjepa/bin/python eval.py --config-name $EVALCFG policy=$POLICY seed=$s output.dir=$o 2>&1 | grep --line-buffered -v -i "warn\|deprecat" | grep --line-buffered -E "success_rate|position cost|rror|Traceback|[Aa]bort|Killed|CUDA|EGL" | sed -u "s/^/[$tag p$s] /" | cut -c1-260; r=${PIPESTATUS[0]}; [ $r -ne 134 ] && break; done; exit $r ) & pids="$pids $!"
done
for p in $pids; do wait $p || rc=1; done
echo "rc=$rc elapsed=${SECONDS}s $(hostname -s)"; exit $rc
