#!/bin/bash
#SBATCH --job-name=reldur_smoke
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=cs,cpu_short
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/js16012/tmp/bypass/reldist/%x_%j.out
set -e
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp/bypass/reldist PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=
export RD_DUR=1 RD_N=300 RD_TS=43 RD_OUT=/scratch/js16012/tmp/bypass/reldist/duration_smoke.json
cd /scratch/js16012/H-JEPA_official/h_jepa
/scratch/js16012/envs/hjepa/bin/python diag_reldist.py
