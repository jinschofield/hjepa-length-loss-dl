#!/bin/bash
#SBATCH --account=ds_ga_1008_002-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=80G
#SBATCH --time=08:00:00
#SBATCH --requeue
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
# Dec 11 (grid kit): planner seeds 42 43 44 of one grid twin on one hierarchical evaluation, three processes on ONE GPU.
# E, NAME (the trained cell; the twin NAME_fd2 is evaluated), BOT, TOPK (verify kinds), LOWER (lower object, or none for e2e), EVI.
source /scratch/js16012/burst_grid/jobs/grid_body_eval.sh
