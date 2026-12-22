#!/bin/bash
#SBATCH --account=torch_pr_1492_general
#SBATCH --job-name=sp_smokeM
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --output=/scratch/js16012/tmp/bypass/stitchpos/logs/%x_%j.out
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8
cd /scratch/js16012/tmp/bypass/stitchpos; SMOKE=1 UNITS=$PWD/units_all.txt bash sp_multi.sbatch 2>&1 | cut -c1-600
