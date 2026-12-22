#!/bin/bash
#SBATCH --account=torch_pr_1492_general
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:30:00
#SBATCH --job-name=bm16_smoke
#SBATCH --output=/scratch/js16012/tmp/bypass/bm16/logs/%x_%j.out
# Dec 16 CPU smoke: every new head kind x environment (30-episode caches, tiny heads, loading through load_head as the planner hook does,
# encoder-hash check against the twin), then train_l3 --tdist_weight 1.0 for 60 steps per environment. Planners need CUDA: not run here.
source /scratch/js16012/tmp/bypass/bm16/common.sh; source $D/steps.sh
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8 SMOKE=1 DEV=cpu HR=$D/smoke; SM=_smoke; DEVA="--device cpu"; rm -rf $D/smoke $D/smoke_ckpts $D/SMOKE_OK_*; SECONDS=0
for UNIT in ${UNITS:-pusht cube scene}; do step_heads; r=$?; echo "SMOKE heads $UNIT rc=$r elapsed=${SECONDS}s"; [ $r -eq 0 ] && date > $D/SMOKE_OK_heads_$UNIT; done
for e in ${UNITS:-pusht cube scene}; do ENVS=$e step_td1train; r=$?; echo "SMOKE td1 $e rc=$r elapsed=${SECONDS}s"; [ $r -eq 0 ] && date > $D/SMOKE_OK_td1_$e; done
ls $D/SMOKE_OK_*; [ $(ls $D/SMOKE_OK_* | wc -l) -eq $((2 * $(echo ${UNITS:-pusht cube scene} | wc -w))) ] && { echo "SMOKE PASS"; exit 0; } || { echo "SMOKE FAIL"; exit 1; }
