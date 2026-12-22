#!/bin/bash
#SBATCH --account=torch_pr_1492_general
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=/scratch/js16012/tmp/bypass/levelflat/logs/%x_%j.out
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=
cd /scratch/js16012/H-JEPA_official/h_jepa
set -o pipefail; /scratch/js16012/envs/hjepa/bin/python /scratch/js16012/tmp/bypass/levelflat/fit_pusht_poseprobe.py ${ARMS:?} 2>&1 | grep --line-buffered -v -i "warn\|INFO" | grep --line-buffered -v "^$" | cut -c1-1200
echo "rc=${PIPESTATUS[0]} $(date)"
