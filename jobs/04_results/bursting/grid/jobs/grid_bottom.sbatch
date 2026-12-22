#!/bin/bash
#SBATCH --account=ds_ga_1008_002-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=80G
#SBATCH --time=16:00:00
#SBATCH --requeue
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
# Dec 11 (grid kit): the "length" lower level <E>_lewm_seg1_rf at seed 42 (config of the same name; FourRoom: new config, 10 epochs,
# batch 128 as fourroom_lewm), then its flat-planner evaluation (planner seeds 42 43 44 packed). Account set by the chain (-A). E = fourroom.
source /scratch/js16012/burst_grid/jobs/grid_body_bottom.sh
