# Dec 11. Body of grid_e2e.sbatch: one end-to-end cell (E, ARM, BOT) with main_hjepa.py at seed 42, then its _fd2 twin and verify_grid.py.
# Resumes from lightning_resume (requeue or a resubmission by the chain after TIMEOUT). Optional BATCH, OVERRIDES (smoke test only), NAME.
source ${GRID_COMMON:-/scratch/js16012/burst_grid/jobs/grid_common.sh} || exit 9
envrow ${E:?} || exit 9; ARM=${ARM:?}; BOT=${BOT:?}; N=${NAME:-$(xname $E $ARM $BOT)}; D=$H/ckpts/$ENVDIR/$N/seed42; OBJ=$D/${N}_object.ckpt
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; cd $R/h_jepa; SECONDS=0
A="$(xargs_ $E $ARM $BOT | sed "s/output_model_name=[^ ]*/output_model_name=$N/") ${BATCH:+loader.batch_size=$BATCH} ${OVERRIDES:-}"
stage "grid end-to-end $N on $(cat /proc/sys/kernel/hostname 2>/dev/null)"; command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
[ -f config/train/$(xconfig $E $ARM $BOT).yaml ] || { echo "BLOCKED: config $(xconfig $E $ARM $BOT) missing (run grid_install.sh)"; exit 3; }
( while sleep 600; do nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader 2>/dev/null | sed 's/^/[gpu] /'; done ) & mon=$!
if [ ! -f $D/DONE ]; then
  for f in $TRAINH5 $VALH5; do [ -f $H/$f.h5 ] || { echo "missing dataset $H/$f.h5"; exit 4; }; done
  $P -c "import torch; print('cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0))" || { echo "GPU_FAIL"; exit 1; }
  echo "CMD main_hjepa.py $A"
  $P main_hjepa.py $A 2>&1 | grep --line-buffered -v -i "warn\|deprecat" | grep --line-buffered -v "^\s*$" | tr '\r' '\n' | grep --line-buffered -E "Epoch [0-9]+/[0-9]+ .*(000|999)/|done in|rror|Trace|Killed|saved|out of memory|segment" | cut -c1-220
  rc=${PIPESTATUS[0]}; echo "train rc=$rc elapsed=${SECONDS}s"
  [ $rc -eq 0 ] && [ -f $OBJ ] && echo "$(date) rc=0 $A" > $D/DONE
  [ -f $D/DONE ] || exit 1
fi
kill $mon 2>/dev/null; T=${N}_fd2; TO=$H/ckpts/$ENVDIR/$T/seed42/${T}_object.ckpt
[ -f $TO ] || CUDA_VISIBLE_DEVICES= CKPT_SEED=42 HJEPA_CKPT_ENV=$ENVDIR $P make_forced_dur.py $N $T 2 2>&1 | grep -E "saved|rror|Trace"
CUDA_VISIBLE_DEVICES= $P $JG/verify_grid.py none $BOT $OBJ:$(topkind $ARM) $TO:$(topkind $ARM) 2>&1 | grep -v -i "warn" | tee -a $H/ckpts/$ENVDIR/grid_${E}_e2e_VERIFY.txt
rc=${PIPESTATUS[0]}; echo "rc=$rc elapsed=${SECONDS}s"; exit $rc
