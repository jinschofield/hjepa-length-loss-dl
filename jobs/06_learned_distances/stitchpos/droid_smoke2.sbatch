#!/bin/bash
#SBATCH --account=torch_pr_1492_general
#SBATCH --job-name=sp_smokeD2
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --time=00:40:00
#SBATCH --output=/scratch/js16012/tmp/bypass/stitchpos/logs/%x_%j.out
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES= TMPDIR=/scratch/js16012/tmp
P=/scratch/js16012/envs/hjepa/bin/python; D=/scratch/js16012/tmp/bypass/stitchpos; SM=$D/smoke; cd $D
for r in pca16 hist4 nuis1536; do $P droid_stitch.py --rep $r --out $SM/droid_$r/sp_s42 --pairs $SM/droid_pairs.pt --thr q90 --smoke --device cpu 2>&1 | grep -E "^(DATA|VAL)|rror|Trace|Killed" | cut -c1-300; done
