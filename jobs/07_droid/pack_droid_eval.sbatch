#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=h200_cds,h200_public,a100_cds,l40s_public
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH --requeue
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
# Packed DROID open-loop eval (Dec 14): for each model in MODELS, make the fd3 twin if missing, then run planner seeds
# PSEEDS (default 1 2 3) as three concurrent processes on ONE GPU.  Output: results/droid/<model>_fd3/${SUB:-droid_l2}/p<s>.
# Idempotent: a planner seed with eval.csv is skipped; droid_eval skips clips already saved, so a requeue resumes.
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
H=$HJEPA_HOME; R=/scratch/js16012/H-JEPA_official; PY=/scratch/js16012/envs/hjepa/bin/python; SUB=${SUB:-droid_l2}
cd $R/h_jepa; SECONDS=0; rc=0
( while sleep 300; do nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader | sed 's/^/[gpu] /'; done ) & mon=$!
for M in ${MODELS:?}; do T=${M}_fd3; POL=$H/ckpts/droid/$T/seed42/${T}_object.ckpt
  [ -f $H/ckpts/droid/$M/seed42/DONE ] || { echo "model $M is not trained"; rc=1; continue; }
  [ -f $POL ] || CUDA_VISIBLE_DEVICES= CKPT_SEED=42 HJEPA_CKPT_ENV=droid $PY make_forced_dur.py $M $T 3 2>&1 | grep -v -i "warn\|deprecat" | tail -2
  [ -f $POL ] || { echo "twin missing for $M"; rc=1; continue; }
  pids=""
  for s in ${PSEEDS:-1 2 3}; do o=$H/results/droid/$T/$SUB/p$s; [ -f $o/eval.csv ] && { echo "done: $T p$s"; continue; }; mkdir -p $o
    ( $PY eval.py --config-name droid_l2 policy=$POL seed=$s output.dir=$o hydra.run.dir=$o/hydra 2>&1 | grep --line-buffered -v -i "warn\|deprecat" | grep --line-buffered -E "^ep |episodes in|rror|Traceback|Killed|CUDA" | sed -u "s/^/[$T p$s] /"; exit ${PIPESTATUS[0]} ) & pids="$pids $!"
  done
  for p in $pids; do wait $p || rc=1; done
  for s in ${PSEEDS:-1 2 3}; do f=$H/results/droid/$T/$SUB/p$s/eval.csv; [ -f $f ] && echo "[$T p$s] end_distance $(sed -n 2p $f | cut -d, -f1)" || rc=1; done
done
kill $mon 2>/dev/null; echo "rc=$rc elapsed=${SECONDS}s"; exit $rc
