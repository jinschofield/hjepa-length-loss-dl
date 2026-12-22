#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=cs,cpu_short
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --job-name=predacc
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
# Dec 11: predictor accuracy plain vs length loss (predacc_prediction_dec11.md). CPU only, nothing trained. Args: ENV [ENV ...]; DQUICK=1 smoke.
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1 OMP_NUM_THREADS=16 CUDA_VISIBLE_DEVICES=
cd /scratch/js16012/tmp/bypass
for pe in "$@"; do
  /scratch/js16012/envs/hjepa/bin/python predacc_dec11.py $pe 2>&1 | grep --line-buffered -v -i "warn\|INFO"
done
echo "== done $(date)"
