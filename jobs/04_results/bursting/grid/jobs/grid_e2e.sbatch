#!/bin/bash
#SBATCH --account=ds_ga_1008_002-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=80G
#SBATCH --time=16:00:00
#SBATCH --requeue
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
# Dec 11 (grid kit): one END-TO-END cell (both levels trained jointly by main_hjepa.py, resumes from lightning_resume after a requeue or
# a resubmission), then its held-length-2 twin and verify_grid.py (kinds of both levels). E, ARM, BOT. Optional BATCH (loader.batch_size).
source /scratch/js16012/burst_grid/jobs/grid_body_e2e.sh
