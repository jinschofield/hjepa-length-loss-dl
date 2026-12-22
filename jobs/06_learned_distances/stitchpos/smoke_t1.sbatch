#!/bin/bash
#SBATCH --account=torch_pr_1492_general
#SBATCH --job-name=sp_smokeT1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/js16012/tmp/bypass/stitchpos/logs/%x_%j.out
export PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8
cd /scratch/js16012/tmp/bypass/stitchpos; /scratch/js16012/envs/hjepa/bin/python build_nuis_cache.py gauss 1536 300 2>&1 | grep -E "NUIS.*train|rror|Trace" | cut -c1-200
KD=gauss1536 SMOKE=1 bash sp_t1.sbatch
