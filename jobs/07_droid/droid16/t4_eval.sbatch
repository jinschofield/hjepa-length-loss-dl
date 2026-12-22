#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=05:00:00
#SBATCH --output=/scratch/js16012/tmp/bypass/droid16/logs/%x_%j.out
# Dec 16 droid16 Task 4b: the plain model's fd3 twin plans the 16 DROID clips with a learned-distance head in the level-2 cost (DISTCOST hook, opt-in env).
# MODEL (plain base name), CELLS = "kind[:only:pow] ..." (default mode: added, weight 1, POW 2). Planner seeds 1-3 as three processes on one GPU, cells in turn.
# Output: results/droid/<MODEL>_fd3/droid_l2_dc_<kind>[_p<pow>o<only>]/p<s>/eval.csv. First: a 1-clip GPU smoke of the first cell (must print the hook line).
source /scratch/js16012/tmp/bypass/droid16/common.sh; export OMP_NUM_THREADS=4; T=${MODEL:?}_fd3; POL=$(obj $T); SECONDS=0; rc=0; gpumon; mon=$MON; cd $R/h_jepa
grep -q "DISTCOST hook" hierarchical_solver.py || { echo "solver not patched"; exit 6; }; [ -f $POL ] || { echo "no twin"; exit 5; }
cell(){ IFS=: read k only pw <<< "$1"; only=${only:-0}; pw=${pw:-2}; tag=droid_l2_dc_$k; [ "$only$pw" = 02 ] || tag=${tag}_p${pw}o${only}
  export DISTCOST=$D/plan/heads/$MODEL/${k}_s42.pt DISTCOST_KIND=$k DISTCOST_W=1 DISTCOST_POW=$pw DISTCOST_ONLY=$only DISTCOST_LEVEL=2 DISTCOST_LIB=$DD/code/heads.py; }
ev(){ $P eval.py --config-name droid_l2 policy=$POL seed=$1 output.dir=$2 hydra.run.dir=$2/hydra $3 2>&1 | grep --line-buffered -v -i "warn\|deprecat" | grep --line-buffered -E "^ep |episodes in|distance cost|distance head|rror|Traceback|Killed|CUDA"; return ${PIPESTATUS[0]}; }
set -- ${CELLS:-qrl crl t2g podreg hilp}; cell $1; [ -f $DISTCOST ] || { echo "no head $DISTCOST"; exit 4; }
CUDA_VISIBLE_DEVICES= $P $D/code/check_head.py $DISTCOST $POL 2>&1 | grep -E "HEAD OK|rror|Trace"
if [ ! -f $D/GPU_SMOKE_OK_$MODEL ]; then o=$D/smoke/gpu_$MODEL; rm -rf $o; mkdir -p $o; ev 1 $o num_eval=1 > $o/log.txt; r=$?; sed 's/^/[smoke] /' $o/log.txt | cut -c1-400
  { [ $r -eq 0 ] && [ -f $o/eval.csv ] && grep -q "distance cost: level 2 weight 1.0 pow 2.0" $o/log.txt; } && date > $D/GPU_SMOKE_OK_$MODEL || { echo "GPU smoke failed rc=$r"; kill $mon; exit 7; }; echo "gpu smoke ok at ${SECONDS}s"; fi
for c in "$@"; do cell $c; [ -f $DISTCOST ] || { echo "no head $DISTCOST"; rc=1; continue; }; pids=""
  for s in ${PSEEDS:-1 2 3}; do o=$H/results/droid/$T/$tag/p$s; [ -f $o/eval.csv ] && { echo "done: $tag p$s"; continue; }; mkdir -p $o
    ( ev $s $o "" | grep --line-buffered -v "^ep " | sed -u "s/^/[$tag p$s] /" | cut -c1-400; exit ${PIPESTATUS[0]} ) & pids="$pids $!"; done
  for p in $pids; do wait $p || rc=1; done
  for s in ${PSEEDS:-1 2 3}; do f=$H/results/droid/$T/$tag/p$s/eval.csv; [ -f $f ] && echo "[$T $tag p$s] end_distance $(sed -n 2p $f | cut -d, -f1)" || rc=1; done; echo "done $tag at ${SECONDS}s"; done
kill $mon 2>/dev/null; echo "rc=$rc elapsed=${SECONDS}s"; exit $rc
