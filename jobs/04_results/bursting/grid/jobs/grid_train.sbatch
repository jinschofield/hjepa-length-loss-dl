#!/bin/bash
#SBATCH --account=ds_ga_1008_002-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=80G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
# Dec 11 (grid kit): level 2 on one FROZEN lower level (seed 42), one process per arm on ONE GPU (ARMS_RUN, up to 4), then the
# held-length-2 twins and verify_grid.py (level-1 hash equal to the lower level, kinds of both levels). E, BOT (plain | len), ARMS_RUN.
source /scratch/js16012/burst_grid/jobs/grid_body_train.sh
