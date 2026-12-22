#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=cs,cpu_short
#SBATCH --cpus-per-task=16
#SBATCH --mem=14G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/js16012/tmp/bypass/swap_xenv/logs/%x_%A_%a.out
# Dec 10 cross-model stored-set swap, AntMaze on CPU: used for the SMOKE test only (one python process per task, OSMesa).  The full AntMaze run is
# xs_ant_gpu.sbatch, because the unchanged AntMaze baselines (ant_l2_seg, p42) were evaluated on GPU and a CPU run would not match them.
export ENV=ant PLAIN=l2o_fixed2 LL=l2o_rand_uni EVALCFG=ant_l2_seg K=50 ONE_PER_PROC=1
exec bash /scratch/js16012/tmp/bypass/swap_xenv/xs_eval.sh
