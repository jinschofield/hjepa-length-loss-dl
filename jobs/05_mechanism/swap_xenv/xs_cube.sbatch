#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=cs,cpu_short
#SBATCH --cpus-per-task=16
#SBATCH --mem=14G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/js16012/tmp/bypass/swap_xenv/logs/%x_%A_%a.out
# Dec 10 cross-model stored-set swap, cube, CPU.  Full: --array=0-19 (2 conditions x 10 shards).  Smoke: SMOKE=1 --array=0-1 (2 tasks per condition).
export ENV=cube PLAIN=cube_l2o_fixed2 LL=cube_l2o_rand_uni EVALCFG=cube_l2_seg K=10 
exec bash /scratch/js16012/tmp/bypass/swap_xenv/xs_eval.sh
