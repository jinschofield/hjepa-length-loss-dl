#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=a100_cds,l40s_public
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=07:59:00
#SBATCH --job-name=pod_train
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
# Dec 13: positive-only distance heads (podreg, podsig) + a Torch QRL control (AntMaze only), training seed 42, packed on ONE GPU.
# (1) level-2 latent caches of the plain models on the training and validation splits (skipped if present); (2) 5 heads at once,
# each 3e5 steps or MAXMIN minutes. Idempotent per head (head.pt present = done).
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1
case $(hostname -s) in gh107|ga042|gh125|gh113|ga039|ga035|ga020|gl026|ga036|gh101|gh102|gh106|gh109|gh111|gh112|gh114|gh118|gh119|gh120|gh121|gh131|gh132) if [ -z "$RESUB" ]; then echo "bad node $(hostname -s): resubmitting once"; RESUB=1 sbatch --export=ALL,RESUB=1 --job-name=${SLURM_JOB_NAME} "$0"; else echo "bad node again: stop"; fi; exit 99;; esac
P=/scratch/js16012/envs/hjepa/bin/python; H=$HJEPA_HOME; C=/scratch/js16012/baselines/distance; MAXMIN=${MAXMIN:-400}
cd $C; SECONDS=0; echo "node $(hostname -s)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
for e in ant fourroom; do
  case $e in ant) M=l2o_fixed2; D=ant; L=$H/l3cache/l1;; fourroom) M=fourroom_l2o_fixed2; D=fourroom; L=$H/l3cache/fourroom_l1;; esac
  for sp in train val; do out=$H/l3cache/dist_${e}_s42_l2z_$sp.pt; [ -f $out ] && { echo "cache present: $out"; continue; }
    $P build_cache.py --model $H/ckpts/$D/$M/seed42/${M}_object.ckpt --twin $H/ckpts/$D/${M}_fd2/seed42/${M}_fd2_object.ckpt --l1 ${L}_$sp.pt --out $out 2>&1 | grep -E "ENC|saved|rror|Trace|Killed" | cut -c1-300
    [ -f $out ] || { echo "BLOCKED: cache $out not written"; exit 4; }; done; done
echo "caches done at ${SECONDS}s"
( while sleep 600; do nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader 2>/dev/null | sed 's/^/[gpu] /'; done ) & mon=$!
pids=""
for u in ${UNITS:-ant:podreg ant:podsig ant:qrl fourroom:podreg fourroom:podsig}; do IFS=: read -r e k <<< "$u"; o=$H/distheads/$e/s42/$k/head.pt
  [ -f $o ] && { echo "done: $u"; continue; }; mkdir -p $(dirname $o)
  ( OMP_NUM_THREADS=2 $P train_heads.py --kind $k --cache $H/l3cache/dist_${e}_s42_l2z_train.pt --val_cache $H/l3cache/dist_${e}_s42_l2z_val.pt --out $o --max_minutes $MAXMIN > $(dirname $o)/train.log 2>&1; r=$?
    grep -E "^(HEAD|VAL|SAVED)|time cap|rror|Trace" $(dirname $o)/train.log | sed "s/^/[$u] /" | cut -c1-600; exit $r ) & pids="$pids $!"; done
rc=0; for p in $pids; do wait $p || rc=1; done; kill $mon 2>/dev/null
echo "rc=$rc elapsed=${SECONDS}s"; exit $rc
