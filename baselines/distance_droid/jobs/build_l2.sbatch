#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=cs,cpu_short
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=/scratch/js16012/baselines/distance_droid/logs/%x_%j.out
export OMP_NUM_THREADS=16 CUDA_VISIBLE_DEVICES= PYTHONUNBUFFERED=1
H=/scratch/js16012/hjepa_home/l3cache; O=/scratch/js16012/baselines/distance_droid/cache; P=/scratch/js16012/envs/hjepa/bin/python
for sp in val train; do [ -f $O/droid_l2w1_$sp.pt ] || $P /scratch/js16012/baselines/distance_droid/code/build_l2.py --l1 $H/droid_l1_$sp.pt --out $O/droid_l2w1_$sp.pt 2>&1 | grep -v -i warn; done
ls -la $O
