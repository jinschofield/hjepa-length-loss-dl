#!/bin/bash
#SBATCH --account=torch_pr_1492_general
#SBATCH --job-name=sp_cross
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:40:00
#SBATCH --output=/scratch/js16012/tmp/bypass/stitchpos/logs/%x_%j.out
export PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8
P=/scratch/js16012/envs/hjepa/bin/python; D=/scratch/js16012/tmp/bypass/stitchpos; HD=/scratch/js16012/hjepa_home/distheads/ant/s42; cd $D
a=""; for v in podreg qrl podsig $(ls $HD | grep -E "^(sp_|podexp)"); do [ -f $HD/$v/head.pt ] && a="$a $v=$HD/$v/head.pt"; done
$P crosscheck.py --out $D/cross.json $a 2>&1 | grep -E "CROSS|missing|rror|Trace" | cut -c1-700
