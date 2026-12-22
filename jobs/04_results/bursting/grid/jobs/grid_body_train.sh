# Dec 11. Body of grid_train.sbatch: level 2 on the FROZEN lower level (E, BOT), one process per arm in ARMS_RUN on ONE GPU, with the
# l2o recipes (armspec of hier_common.sh: 5 epochs x 71875 steps, batch 128, length loss 0.1). Resumes from resume.pt. Then the _fd2 twins
# and verify_grid.py with the lower level's hash. Optional TRAIN_EXTRA (smoke test only), THREADS.
source ${GRID_COMMON:-/scratch/js16012/burst_grid/jobs/grid_common.sh} || exit 9
envrow ${E:?} || exit 9; BOT=${BOT:?}; RUN=${ARMS_RUN:?}; LOBJ=$(lowerobj $E $BOT); CP=${CP_OVERRIDE:-$(cachep $E $BOT)}; cd $R/h_jepa; SECONDS=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
stage "grid frozen level 2 | env $E | bottom $BOT ($LOBJ) | arms: $RUN | node $(cat /proc/sys/kernel/hostname 2>/dev/null)"
[ -n "${LOWER_OVERRIDE:-}" ] && LOBJ=$LOWER_OVERRIDE
[ -f $LOBJ ] || { echo "BLOCKED: lower level $LOBJ missing"; exit 3; }
for sp in val train; do [ -f ${CP}_$sp.pt ] || { echo "BLOCKED: cache ${CP}_$sp.pt missing (cache job)"; exit 6; }; done
[ "${TL_DEV:-cuda}" = cpu ] || $P -c "import torch; print('cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0))" || { echo "GPU_FAIL"; exit 1; }
( while sleep 600; do nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader 2>/dev/null | sed 's/^/[gpu] /'; done ) & mon=$!
pids=""
for arm in $RUN; do FN=${NAME_PREFIX:-}$(fname $E $arm $BOT); D=$H/ckpts/$ENVDIR/$FN/seed42; [ -f $D/DONE ] && { echo "trained: $FN"; continue; }
  A="--name $FN --seed 42 --level 2 --config ${E}_hjepa_l2_seg --pretrained $LOBJ --cache ${CP}_train.pt --val_cache ${CP}_val.pt --out_root $H/ckpts/$ENVDIR $(armspec $arm) --log_every 2000 ${TRAIN_EXTRA:-}"
  echo "CMD [$arm] TRAIN_SEED=42 train_l3.py $A"
  ( TRAIN_SEED=42 OMP_NUM_THREADS=${THREADS:-3} MKL_NUM_THREADS=${THREADS:-3} $P train_l3.py $A 2>&1 | grep --line-buffered -v -i "warn\|deprecat" \
      | grep --line-buffered -E "step [0-9]*000/|epoch [0-9]+:|rror|Trace|saved|mode |resumed|factored|Killed|memory|training items" | sed -u "s/^/[$arm] /" | cut -c1-260
    exit ${PIPESTATUS[0]} ) & pids="$pids $!"
done
rc=0; for p in $pids; do wait $p || rc=1; done; kill $mon 2>/dev/null
stage "held-length-2 twins and the level-1 check"; objs=""
for arm in $RUN; do FN=${NAME_PREFIX:-}$(fname $E $arm $BOT); D=$H/ckpts/$ENVDIR/$FN/seed42; T=${FN}_fd2; TO=$H/ckpts/$ENVDIR/$T/seed42/${T}_object.ckpt
  [ -f $D/DONE ] || { echo "$FN: not finished"; rc=1; continue; }
  [ -f $TO ] || CUDA_VISIBLE_DEVICES= CKPT_SEED=42 HJEPA_CKPT_ENV=$ENVDIR $P make_forced_dur.py $FN $T 2 2>&1 | grep -E "saved|rror|Trace"
  objs="$objs $D/${FN}_object.ckpt:$(topkind $arm)"; [ -f $TO ] && objs="$objs $TO:$(topkind $arm)" || { echo "$T: twin missing"; rc=1; }
done
if [ -n "$objs" ]; then CUDA_VISIBLE_DEVICES= $P $JG/verify_grid.py $LOBJ $BOT $objs 2>&1 | grep -v -i "warn" | tee -a $H/ckpts/$ENVDIR/grid_${E}_${BOT}_VERIFY.txt; [ ${PIPESTATUS[0]} -eq 0 ] || rc=1; fi
echo "rc=$rc elapsed=${SECONDS}s"; exit $rc
