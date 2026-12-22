#!/bin/bash
#SBATCH --account=torch_pr_1492_general
#SBATCH --partition=l40s_public,h200_public
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=01:55:00
#SBATCH --requeue
#SBATCH --job-name=bm16_fr2
#SBATCH --output=/scratch/js16012/tmp/bypass/bm16/logs/%x_%j.out
# Dec 17: FourRoom far finish (plain + T2G, both + T2G). Runs the Dec 16 worker body (one planner seed at a time, chunk resume, units from
# fr_units.txt without metrics.yaml) under an inner 110-minute limit so that the status table is refreshed once at the end of the job.
D=/scratch/js16012/tmp/bypass/bm16; timeout 6600 bash $D/fr_worker.sbatch; rc=$?; python3 $D/status.py 2>/dev/null; echo "worker rc=$rc"; exit 0
