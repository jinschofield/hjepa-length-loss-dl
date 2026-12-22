#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=cs,cpu_short
#SBATCH --job-name=droid_seeds_table
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/js16012/tmp/bypass/droid_seeds_table_%j.out
export TMPDIR=/scratch/js16012/tmp OMP_NUM_THREADS=2
cd /scratch/js16012/tmp; /scratch/js16012/envs/hjepa/bin/python /scratch/js16012/tmp/bypass/droid_seeds_table.py 2>&1 | grep -v -i warn
