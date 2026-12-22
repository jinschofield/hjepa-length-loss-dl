#!/bin/bash
#SBATCH --account=torch_pr_1492_general
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/js16012/tmp/bypass/bm16/logs/%x_%j.out
# Dec 16 baseline-matrix fill: STEP = heads | td1train | twins | td1eval | headeval | antd5 (steps.sh). Idempotent: finished heads, models and planner seeds are skipped.
source /scratch/js16012/tmp/bypass/bm16/common.sh; source $D/steps.sh
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8
SECONDS=0; echo "STEP ${STEP:?} UNIT ${UNIT:-} ENVS ${ENVS:-} FULL ${FULL:-} SMOKE ${SMOKE:-0} node $(hostname -s) restart ${SLURM_RESTART_COUNT:-0}"; rc=0
for st in $STEP; do step_$st; r=$?; echo "STEP $st rc=$r elapsed=${SECONDS}s"; [ $r -eq 0 ] || rc=1; done; echo "rc=$rc elapsed=${SECONDS}s"; exit $rc
