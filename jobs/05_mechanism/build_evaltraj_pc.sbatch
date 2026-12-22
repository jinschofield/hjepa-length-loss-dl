#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=cs,cpu_short
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES= TL_DEV=cpu
set -o pipefail; /scratch/js16012/envs/hjepa/bin/python /scratch/js16012/tmp/bypass/build_evaltraj_pc.py ${ENVN:?} 2>&1 | grep -v -i "warn\|deprecat" | grep -v "^\s*$" | head -60 | cut -c1-900
