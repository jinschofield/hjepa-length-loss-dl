#!/bin/bash
#SBATCH --job-name=reldur
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=a100_cds,l40s_public
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:40:00
#SBATCH --output=/scratch/js16012/tmp/bypass/reldist/%x_%j.out
set -e
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp/bypass/reldist PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
export RD_DUR=1 RD_N=4000
cd /scratch/js16012/H-JEPA_official/h_jepa
RD_OUT=/scratch/js16012/tmp/bypass/reldist/duration_ts42.json /scratch/js16012/envs/hjepa/bin/python diag_reldist.py
for s in 43 44; do RD_TS=$s RD_OUT=/scratch/js16012/tmp/bypass/reldist/duration_ts$s.json /scratch/js16012/envs/hjepa/bin/python diag_reldist.py; done
