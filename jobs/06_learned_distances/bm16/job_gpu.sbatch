#!/bin/bash
#SBATCH --account=torch_pr_1492_general
#SBATCH --partition=l40s_public
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=07:59:00
#SBATCH --requeue
#SBATCH --output=/scratch/js16012/tmp/bypass/bm16/logs/%x_%j.out
# Dec 16 baseline-matrix fill: STEP = heads | td1train | twins | td1eval | headeval | antd5 (steps.sh). Idempotent: finished heads, models and planner seeds are skipped.
source /scratch/js16012/tmp/bypass/bm16/common.sh; source $D/steps.sh
badnode; gpu_env; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
SECONDS=0; echo "STEP ${STEP:?} UNIT ${UNIT:-} ENVS ${ENVS:-} FULL ${FULL:-} SMOKE ${SMOKE:-0} node $(hostname -s) restart ${SLURM_RESTART_COUNT:-0}"; rc=0
for st in $STEP; do step_$st; r=$?; echo "STEP $st rc=$r elapsed=${SECONDS}s"; [ $r -eq 0 ] || rc=1; done; echo "rc=$rc elapsed=${SECONDS}s"; exit $rc
