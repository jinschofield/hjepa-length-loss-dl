#!/bin/bash
#SBATCH --account=torch_pr_1492_general
#SBATCH --job-name=sp_pix
#SBATCH --cpus-per-task=16
#SBATCH --mem=60G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/js16012/tmp/bypass/stitchpos/logs/%x_%j.out
export PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1
P=/scratch/js16012/envs/hjepa/bin/python; D=/scratch/js16012/tmp/bypass/stitchpos; O=/scratch/js16012/hjepa_home/distheads/ant/s42/stitch_pairs; mkdir -p $O; cd $D; SECONDS=0
$P pix_feats.py $D/smoke/pix_200.pt 200 2>&1 | grep -v -i warn | tail -3; echo "probe ${SECONDS}s"
[ -f $D/smoke/pix_200.pt ] || exit 3
$P pix_feats.py $O/pix_feats.pt 2>&1 | grep -v -i warn | tail -3; echo "elapsed=${SECONDS}s"
