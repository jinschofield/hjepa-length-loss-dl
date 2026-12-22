#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=cs,cpu_short
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:40:00
#SBATCH --output=/scratch/js16012/baselines/distance_droid/logs/%x_%j.out
export OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES= PYTHONUNBUFFERED=1 TMPDIR=/scratch/js16012/tmp HJEPA_CODE=/scratch/js16012/H-JEPA_official/h_jepa
cd /scratch/js16012/baselines/distance_droid/code; P=/scratch/js16012/envs/hjepa/bin/python; rc=0
$P tests/test_droid.py 2>&1 | grep -v -i "warn" || rc=1
for t in test_pod test_heads; do $P -c "import sys,inspect; sys.path[:0]=[\"tests\",\".\"]; m=__import__(\"$t\"); fs=[f for n,f in inspect.getmembers(m,inspect.isfunction) if n.startswith(\"test_\")]; [f() for f in fs]; print(\"$t\", len(fs), \"tests passed\")" 2>&1 | grep -v -i warn | tail -3; done
# real-data CPU smoke: tiny heads on the real caches (300 train / 8 val episodes)
for k in qrl t2g podsig; do $P train_droid.py --kind $k --rep hist4 --out /scratch/js16012/baselines/distance_droid/runs/smoke/cpu_$k --smoke --device cpu 2>&1 | grep -E "DATA|VAL|DONE|Error|error" ; done
echo rc=$rc
