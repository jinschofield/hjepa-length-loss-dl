#!/bin/bash
#SBATCH --account=ds_ga_1008_002-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=80G
#SBATCH --time=03:00:00
#SBATCH --requeue
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
# Dec 11 (grid kit): level-1 cache (val + train split) of one frozen lower level at seed 42. E, BOT (plain | len).
source /scratch/js16012/burst_grid/jobs/grid_body_cache.sh
