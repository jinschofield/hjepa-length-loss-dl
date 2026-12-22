#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=h200_cds,h200_public,a100_cds,l40s_public
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=07:59:00
#SBATCH --requeue
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
# Dec 13: several DIFFERENT train_l3 arms of one env as processes on ONE GPU.  ENVDIR, SPECS (file: one "NAME|train_l3 args" per line), SEED_RUN 42.
# Idempotent: an arm with DONE is skipped; train_l3 resumes from resume.pt after a requeue or a resubmission.
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1 OMP_NUM_THREADS=3
# bad nodes are excluded at submission (partition a100_cds,l40s_public at submission); a self-resubmission would break afterok chains
cd /scratch/js16012/H-JEPA_official/h_jepa; SECONDS=0; pids=""; names=""
while IFS='|' read -r name args; do [ -z "$name" ] && continue; names="$names $name"
  [ -f $HJEPA_HOME/ckpts/${ENVDIR:?}/$name/seed42/DONE ] && { echo "already finished: $name"; continue; }
  ( TRAIN_SEED=42 /scratch/js16012/envs/hjepa/bin/python train_l3.py --name $name --seed 42 $args 2>&1 | grep --line-buffered -v -i "warn\|deprecat" | sed -u "s/^/[$name] /" ) & pids="$pids $!"
done < ${SPECS:?}
( while sleep 600; do nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader | sed 's/^/[gpu] /'; done ) & mon=$!
rc=0; for p in $pids; do wait $p || rc=1; done; kill $mon 2>/dev/null
for name in $names; do [ -f $HJEPA_HOME/ckpts/$ENVDIR/$name/seed42/DONE ] || rc=1; done
echo "rc=$rc elapsed=${SECONDS}s"; exit $rc
