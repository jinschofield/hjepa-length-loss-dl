#!/bin/bash
#SBATCH --account=torch_pr_1492_general
#SBATCH --partition=l40s_public
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=01:55:00
#SBATCH --requeue
#SBATCH --job-name=bm16_fr
#SBATCH --output=/scratch/js16012/tmp/bypass/bm16/logs/%x_%j.out
# Dec 16: FourRoom worker. ONE planner seed at a time, time limit under 2 h (root cancels low-GPU-use jobs at the first half-hour sweep after
# 2 h). Takes the next (model, kind, task set, planner seed) of fr_units.txt that has no metrics.yaml and no live lock; the chunked evaluation
# (chunk size 1) resumes from the finished tasks, so a time-out or a preemption loses at most one task. Exits at once when nothing is left.
source /scratch/js16012/tmp/bypass/bm16/common.sh; badnode; gpu_env; SECONDS=0; LK=$D/locks; [ -n "${OMPT:-}" ] && export OMP_NUM_THREADS=$OMPT MKL_NUM_THREADS=$OMPT
unitdir() { local tb=fourroom_l2_seg; [ $3 = far ] && { tb=far_c3; [ $2 = - ] && tb=gpu_c3; }; TB=$tb; UO=$H/results/${1}_fd2/$tb$([ $2 = - ] || echo _dc_$2)/p$4; }
live() { local j; j=$(cat $1/job 2>/dev/null); [ -n "$j" ] && [ "$j" != "$SLURM_JOB_ID" ] && squeue -h -j $j -t R,CF,CG -o %i 2>/dev/null | grep -q .; }
[ -f $D/fr_env.sh ] && source $D/fr_env.sh
echo "fr worker $SLURM_JOB_ID on $(hostname -s) restart ${SLURM_RESTART_COUNT:-0} OMP=${OMP_NUM_THREADS:-unset}"; n=0
while :; do got=""
  while read -r m k st s; do [ -n "$m" ] || continue; unitdir $m $k $st $s; [ -f $UO/metrics.yaml ] && continue; l=$LK/$m.$k.$st.$s
    if ! mkdir $l 2>/dev/null; then live $l && continue; fi
    echo $SLURM_JOB_ID > $l/job; sleep 2; [ "$(cat $l/job)" = "$SLURM_JOB_ID" ] || continue; got="$m $k $st $s"; break
  done < $D/fr_units.txt
  [ -n "$got" ] || { echo "nothing left for this worker (elapsed ${SECONDS}s, $n units)"; break; }
  read -r m k st s <<< "$got"; unitdir $m $k $st $s; c0=$(ls $UO/chunks 2>/dev/null | wc -l); t0=$SECONDS
  ( while sleep 300; do echo "[gpu] $(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader 2>/dev/null) load $(cut -d' ' -f1 /proc/loadavg) chunks $(ls $UO/chunks 2>/dev/null | wc -l)"; done ) & mon=$!
  evalrun $m $k fourroom_l2_seg $TB "$([ $st = far ] && echo $FAR)" $s; r=$?; kill $mon 2>/dev/null
  echo "UNIT $got: rc=$r tasks $c0 -> $(ls $UO/chunks 2>/dev/null | wc -l) in $((SECONDS - t0))s"; rm -rf $LK/$m.$k.$st.$s; n=$((n + 1))
  [ $r -ne 0 ] && [ ! -f $UO/metrics.yaml ] && { echo "unit failed; stop this worker"; exit 1; }
done; exit 0
