# Dec 11. Body of grid_eval.sbatch: the _fd2 twin of NAME, planner seeds 42 43 44 packed, on evaluation EVI of hrow's EVALS
# (1 = normal goals, 2 = far goals). verify_grid.py first (LOWER = the frozen lower object for frozen cells, none for e2e).
source ${GRID_COMMON:-/scratch/js16012/burst_grid/jobs/grid_common.sh} || exit 9
hrow ${E:?} 42 || exit 9; IFS='|' read -r EVC TAG TF OV <<< "$(evalrow ${EVI:?})"; [ -n "$EVC" ] || { echo "no evaluation $EVI for $E"; exit 9; }
T=${NAME:?}_fd2; POL=$H/ckpts/$ENVDIR/$T/seed42/${T}_object.ckpt; cd $R/h_jepa; SECONDS=0
stage "$T | $EVC | tag $TAG | overrides [${OV//,/ }] ${EVAL_EXTRA:-} | node $(cat /proc/sys/kernel/hostname 2>/dev/null)"
[ -f $POL ] || { echo "twin $POL missing (the training job makes it)"; exit 3; }
[ -f $TF ] || { echo "BLOCKED: task file $R/h_jepa/$TF missing"; exit 7; }
CUDA_VISIBLE_DEVICES= $P $JG/verify_grid.py ${LOWER:-none} ${BOT:?} $POL:${TOPK:?} 2>&1 | grep -E "^(OK|FAIL|VERIFY|LOWER)" | cut -c1-300; [ ${PIPESTATUS[0]} -eq 0 ] || { echo "BLOCKED: grid check failed"; exit 4; }
gl_pick; ( while sleep 600; do nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader 2>/dev/null | sed 's/^/[gpu] /'; done ) & mon=$!
pids=""; for s in ${PSEEDS:-42 43 44}; do o=$H/results/$T/$TAG/p$s; [ -f $o/metrics.yaml ] && { echo "done: p$s"; continue; }; mkdir -p $o
  ( for attempt in 1 2 3; do OMP_NUM_THREADS=4 $P eval.py --config-name $EVC policy=$POL seed=$s output.dir=$o ${OV//,/ } ${EVAL_EXTRA:-} 2>&1 | grep --line-buffered -v -i "warn\|deprecat" \
      | grep --line-buffered -E "success_rate|rror|Traceback|[Aa]bort|Killed|CUDA|EGL" | sed -u "s/^/[p$s] /" | cut -c1-260; rc=${PIPESTATUS[0]}; [ $rc -ne 134 ] && break; done; exit $rc ) & pids="$pids $!"; done
rc=0; for p in $pids; do wait $p || rc=1; done; kill $mon 2>/dev/null
for s in ${PSEEDS:-42 43 44}; do [ -f $H/results/$T/$TAG/p$s/metrics.yaml ] || rc=1; done
echo "RESULT $T $TAG: $(results_s $T $TAG)"; echo "rc=$rc elapsed=${SECONDS}s"; exit $rc
