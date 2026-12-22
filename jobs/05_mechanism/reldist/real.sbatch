#!/bin/bash
#SBATCH --job-name=reldist
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=a100_cds,l40s_public
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:50:00
#SBATCH --output=/scratch/js16012/tmp/bypass/reldist/%x_%j.out
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp/bypass/reldist PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
export RD_N=4000 RD_EPOCHS=60 RD_OUT=/scratch/js16012/tmp/bypass/reldist/results.json
cd /scratch/js16012/H-JEPA_official/h_jepa
/scratch/js16012/envs/hjepa/bin/python diag_reldist.py
