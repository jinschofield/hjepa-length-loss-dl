#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=h200_cds,h200_public,a100_cds,l40s_public
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=120G
#SBATCH --time=03:59:00
#SBATCH --requeue
#SBATCH --output=/scratch/js16012/baselines/distance_droid/logs/%x_%j.out
# Dec 13 distance_droid: several heads of ONE representation as concurrent processes on one GPU. REP, KINDS, STEPS, SEED, OUT (run dir), EXTRA.
# Idempotent: a finished head (<out>.json) is skipped, so a requeued job only redoes unfinished heads.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 TMPDIR=/scratch/js16012/tmp
cd /scratch/js16012/baselines/distance_droid/code; P=/scratch/js16012/envs/hjepa/bin/python; SECONDS=0; pids=""; O=${OUT:?}/${REP:?}; mkdir -p $O
for k in ${KINDS:?}; do
  [ -f $O/${k}_s${SEED:-42}.json ] && { echo "done already: $k"; continue; }
  ( $P train_droid.py --kind $k --rep $REP --steps ${STEPS:-50000} --seed ${SEED:-42} --out $O/${k}_s${SEED:-42} ${EXTRA:-} 2>&1 | grep --line-buffered -v -i "warn\|deprecat" | sed -u "s/^/[$REP $k] /" ) & pids="$pids $!"
done
( while sleep 300; do nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader | sed 's/^/[gpu] /'; done ) & mon=$!
rc=0; for p in $pids; do wait $p || rc=1; done; kill $mon 2>/dev/null
for k in $KINDS; do [ -f $O/${k}_s${SEED:-42}.json ] || rc=1; done
echo "rc=$rc elapsed=${SECONDS}s"; exit $rc
