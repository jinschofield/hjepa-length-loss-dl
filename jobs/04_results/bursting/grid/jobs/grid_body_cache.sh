# Dec 11. Body of grid_cache.sbatch: level-1 streams of the frozen lower level (E, BOT) over the val and train splits, at the lower
# level's own 5-step block (a segmented level 1 is encoded with full-length blocks: seg_len = 5, as the planner uses it).
source ${GRID_COMMON:-/scratch/js16012/burst_grid/jobs/grid_common.sh} || exit 9
envrow ${E:?} || exit 9; BOT=${BOT:?}; LOBJ=$(lowerobj $E $BOT); CP=$(cachep $E $BOT); cd $R/h_jepa; SECONDS=0
stage "level-1 cache of $(lowername $E $BOT) (bottom $BOT) on $(cat /proc/sys/kernel/hostname 2>/dev/null)"
lowerdone $E $BOT || { echo "BLOCKED: lower level $LOBJ missing or without DONE"; exit 3; }
CUDA_VISIBLE_DEVICES= $P $JG/verify_grid.py none $BOT $LOBJ:bottom 2>&1 | grep -E "^(OK|FAIL|VERIFY)" | cut -c1-300; [ ${PIPESTATUS[0]} -eq 0 ] || { echo "BLOCKED: lower level of the wrong kind"; exit 4; }
[ -f $(dirname $LOBJ)/normalizer.pt ] || { echo "BLOCKED: no normalizer.pt next to $LOBJ (train_l3 copies it from there)"; exit 5; }
( flock -w 10800 9 || exit 1
  for sp in val train; do o=${CP}_$sp.pt; [ -f $o ] && { echo "present: $o"; continue; }
    OMP_NUM_THREADS=4 $P l3_cache.py --split $sp --pretrained $LOBJ --config $CONFIG --level 1 --out $o.tmp ${CACHE_EXTRA:-} 2>&1 | grep -v -i "warn\|deprecat" | grep -E "episodes|saved|rror|Trace|Killed" | cut -c1-220
    [ -f $o.tmp ] && mv $o.tmp $o; echo "$sp cache elapsed=${SECONDS}s"; done ) 9>$CP.lock
rc=0; for sp in val train; do [ -f ${CP}_$sp.pt ] && echo "cache ok: ${CP}_$sp.pt" || { echo "cache MISSING: ${CP}_$sp.pt"; rc=1; }; done
echo "rc=$rc elapsed=${SECONDS}s"; exit $rc
