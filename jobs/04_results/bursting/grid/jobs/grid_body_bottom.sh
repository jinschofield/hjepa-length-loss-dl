# Dec 11. Body of grid_bottom.sbatch: the "length" lower level <E>_lewm_seg1_rf, seed 42, then the flat planner (3 seeds packed).
source ${GRID_COMMON:-/scratch/js16012/burst_grid/jobs/grid_common.sh} || exit 9
envrow ${E:?} || exit 9; LN=$(lowername $E len); LD=$H/ckpts/$ENVDIR/$LN/seed42; LOBJ=$LD/${LN}_object.ckpt; LRES=$H/results/$LN/$FLATCFG
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; cd $R/h_jepa; SECONDS=0
[ -f config/train/$LN.yaml ] || { echo "BLOCKED: config/train/$LN.yaml missing (run grid_install.sh)"; exit 3; }
stage "$LN seed 42 on $(cat /proc/sys/kernel/hostname 2>/dev/null)"; command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
( while sleep 600; do nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader 2>/dev/null | sed 's/^/[gpu] /'; done ) & mon=$!
if [ ! -f $LD/DONE ]; then
  for f in $TRAINH5 $VALH5; do [ -f $H/$f.h5 ] || { echo "missing dataset $H/$f.h5"; exit 4; }; done
  $P -c "import torch; print('cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0))" || { echo "GPU_FAIL"; exit 1; }
  A="--config-name $LN output_model_name=$LN seed=42 planning_eval.enabled=false final_probing_decoding_eval.enabled=false ${BATCH:+loader.batch_size=$BATCH}"
  echo "CMD main_hjepa.py $A"
  $P main_hjepa.py $A 2>&1 | grep --line-buffered -v -i "warn\|deprecat" | grep --line-buffered -v "^\s*$" | tr '\r' '\n' | grep --line-buffered -E "Epoch [0-9]+/[0-9]+ .*(000|999)/|done in|rror|Trace|Killed|saved|out of memory|segmented level 1" | cut -c1-220
  rc=${PIPESTATUS[0]}; echo "train rc=$rc elapsed=${SECONDS}s"
  [ $rc -eq 0 ] && [ -f $LOBJ ] && echo "$(date) rc=0 $LN seed 42 (grid kit)" > $LD/DONE
  [ -f $LD/DONE ] || exit 1
fi
CUDA_VISIBLE_DEVICES= $P $JG/verify_grid.py none len $LOBJ:bottom 2>&1 | grep -E "^(OK|FAIL|VERIFY)" | cut -c1-300; [ ${PIPESTATUS[0]} -eq 0 ] || { echo "BLOCKED: $LN is not a segmented level 1"; exit 4; }
stage "flat planner on $LN: $FLATCFG, planner seeds 42 43 44"; gl_pick; rc=0; pids=""
TF=assets/eval_trajs/$TASKDIR/$TASKFILE; [ -f $TF ] || { echo "BLOCKED: task file $TF missing"; exit 7; }
for s in 42 43 44; do o=$LRES/p$s; [ -f $o/metrics.yaml ] && { echo "done: p$s"; continue; }; mkdir -p $o
  ( $P eval.py --config-name $FLATCFG policy=$LOBJ seed=$s output.dir=$o 2>&1 | grep --line-buffered -v -i "warn\|deprecat" | grep --line-buffered -E "success_rate|rror|Traceback|EGL|CUDA|Killed" | sed -u "s/^/[p$s] /" | cut -c1-260; exit ${PIPESTATUS[0]} ) & pids="$pids $!"; done
for p in $pids; do wait $p || rc=1; done; kill $mon 2>/dev/null
echo "RESULT $LN $FLATCFG: $(results_s $LN $FLATCFG)"; [ "$(results_n $LN $FLATCFG)" = 3 ] || rc=1
echo "rc=$rc elapsed=${SECONDS}s"; exit $rc
