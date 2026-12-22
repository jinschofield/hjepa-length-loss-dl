#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=cs,cpu_short
#SBATCH --job-name=tdist_cputest
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/js16012/tmp/bypass/tdist/%x_%j.out
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=
cd /scratch/js16012/tmp/bypass/tdist
/scratch/js16012/envs/hjepa/bin/python test_tdist.py 2>&1 | grep -v -i warn; echo "rc=${PIPESTATUS[0]}"
