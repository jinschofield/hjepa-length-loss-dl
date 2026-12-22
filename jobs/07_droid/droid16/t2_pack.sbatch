#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=14
#SBATCH --mem=120G
#SBATCH --time=05:00:00
#SBATCH --output=/scratch/js16012/tmp/bypass/droid16/logs/%x_%j.out
# Dec 16 droid16 Task 2: ranking test at more head seeds, train_droid.py UNCHANGED, into runs/main. SEEDS, REPS, KINDS.
# PAR=rep: one process per (rep) for a single kind (HILP fill at seed 42); default: the kinds of one rep as concurrent processes, reps in turn.
source /scratch/js16012/tmp/bypass/droid16/common.sh; export OMP_NUM_THREADS=2; [ -f $D/SMOKE_OK ] || { echo "no smoke pass"; exit 3; }
cd $DD/code; O=$DD/runs/main; SECONDS=0; rc=0; gpumon; mon=$MON
run(){ local k=$1 rep=$2 s=$3; [ -f $O/$rep/${k}_s$s.json ] && return 0; mkdir -p $O/$rep
  $P train_droid.py --kind $k --rep $rep --steps 50000 --seed $s --out $O/$rep/${k}_s$s --max_minutes 215 2>&1 | eval $FLT | sed -u "s/^/[$rep $k s$s] /" | cut -c1-600; }
for s in ${SEEDS:?}; do
  if [ "${PAR:-kind}" = rep ]; then pids=""; for rep in ${REPS:?}; do for k in ${KINDS:?}; do run $k $rep $s & pids="$pids $!"; done; done; for p in $pids; do wait $p; done
  else for rep in ${REPS:?}; do pids=""; for k in ${KINDS:?}; do run $k $rep $s & pids="$pids $!"; done; for p in $pids; do wait $p; done; echo "done $rep s$s at ${SECONDS}s"; done; fi
  for rep in $REPS; do for k in $KINDS; do [ -f $O/$rep/${k}_s$s.json ] || { echo "missing $rep $k s$s"; rc=1; }; done; done; done
kill $mon 2>/dev/null; echo "rc=$rc elapsed=${SECONDS}s"; exit $rc
