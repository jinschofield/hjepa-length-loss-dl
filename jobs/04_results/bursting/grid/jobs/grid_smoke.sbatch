#!/bin/bash
#SBATCH --account=ds_ga_1008_002-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=80G
#SBATCH --time=03:00:00
#SBATCH --requeue
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
# Dec 11 (grid kit): smoke test of every new code path, tiny sizes, about 1 GPU-hour. Writes $KG/SMOKE_OK only if every step passes;
# the chain submits nothing else until that file exists. Outputs are named grid_smoke_* and deleted at the start of a re-run.
source /scratch/js16012/burst_grid/jobs/grid_body_smoke.sh
