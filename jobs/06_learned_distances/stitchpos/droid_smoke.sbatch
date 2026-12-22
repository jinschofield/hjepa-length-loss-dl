#!/bin/bash
#SBATCH --account=torch_pr_1492_general
#SBATCH --job-name=sp_smokeD
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/js16012/tmp/bypass/stitchpos/logs/%x_%j.out
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES= TMPDIR=/scratch/js16012/tmp NOXY=1
P=/scratch/js16012/envs/hjepa/bin/python; D=/scratch/js16012/tmp/bypass/stitchpos; SM=$D/smoke; cd $D
$P mine_pairs.py --space l2 --cache /scratch/js16012/baselines/distance_droid/cache/droid_l2w1_train.pt --out $SM/droid_pairs.pt --K 1 --anchor_stride 4 --max_episodes 300 --device cpu --dchunk 6000 2>&1 | grep -E "MINED|rror|Trace|Killed" | cut -c1-900
$P droid_stitch.py --quality $SM/droid_pairs.pt 2>&1 | grep -E "QUALITY|rror|Trace" | cut -c1-900
for r in pca16 hist4 nuis1536; do $P droid_stitch.py --rep $r --out $SM/droid_$r/sp_s42 --pairs $SM/droid_pairs.pt --smoke --device cpu 2>&1 | grep -E "^(DATA|VAL)|rror|Trace|Killed" | cut -c1-400; done
$P droid_stitch.py --rep full --out $SM/droid_full/podexp_s42 --smoke --device cpu 2>&1 | grep -E "^(DATA|VAL)|rror|Trace|Killed" | cut -c1-300
