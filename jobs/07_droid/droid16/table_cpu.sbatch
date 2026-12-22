#!/bin/bash
#SBATCH --account=torch_pr_1492_general
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --job-name=d16_table
#SBATCH --output=/scratch/js16012/tmp/bypass/droid16/logs/%x_%j.out
export TMPDIR=/scratch/js16012/tmp OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=; P=/scratch/js16012/envs/hjepa/bin/python; cd /scratch/js16012/tmp
for w in ${WHAT:-seeds t4}; do case $w in
  seeds) echo "=== Task 1: four variants, training seeds 42-47 (droid_seeds_table.py) ==="; $P /scratch/js16012/tmp/bypass/droid_seeds_table.py 2>&1 | grep -v -i warn;;
  t4) echo "=== Task 4: learned distance as the planner cost ==="; $P /scratch/js16012/tmp/bypass/droid16/code/t4_table.py 2>&1 | grep -v -i warn;; esac; done
