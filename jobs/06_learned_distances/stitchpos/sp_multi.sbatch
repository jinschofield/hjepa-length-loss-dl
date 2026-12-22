#!/bin/bash
#SBATCH --account=torch_pr_1492_general
#SBATCH --partition=l40s_public
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=100G
#SBATCH --time=05:00:00
#SBATCH --requeue
#SBATCH --job-name=sp_multi
#SBATCH --output=/scratch/js16012/tmp/bypass/stitchpos/logs/%x_%j.out
# Dec 17: several stitched-positive heads on ONE GPU, each on its own cache. UNITS = file with lines "HROOT TRAIN_CACHE VAL_CACHE NAME LOSS STITCH"
# (STITCH l2 = mine cross-episode neighbours in that cache's latent if HROOT/stitch_pairs/pairs_l2.pt is missing; none = within-episode only).
# Units run in parallel (mining included). Idempotent; heads resume. SMOKE=1: CPU, 300 episodes, tiny heads, outputs under stitchpos/smoke/multi.
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1 NOXY=${NOXY-1}
P=/scratch/js16012/envs/hjepa/bin/python; D=/scratch/js16012/tmp/bypass/stitchpos; cd $D; SECONDS=0; pids=""
echo "node $(hostname -s) restart ${SLURM_RESTART_COUNT:-0} units ${UNITS:?}"; [ -z "$SMOKE" ] && nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
while read -r HROOT TR VA NAME LOSS ST; do [ -z "$NAME" ] && continue; [ -n "$SMOKE" ] && HROOT=$D/smoke/multi/$(basename $(dirname $HROOT))_$(basename $HROOT)
  o=$HROOT/$NAME/head.pt; [ -f $o ] && [ -z "$SMOKE" ] && { echo "done: $o"; continue; }; mkdir -p $HROOT/$NAME $HROOT/stitch_pairs; [ -f $TR ] && [ -f $VA ] || { echo "no cache $TR"; exit 4; }
  ( pa=""; pf=$HROOT/stitch_pairs/pairs_l2.pt
    if [ $ST = l2 ]; then
      ( flock 9; [ -f $pf ] || $P mine_pairs.py --space l2 --cache $TR --out $pf ${SMOKE:+--max_episodes 300 --device cpu --dchunk 6000} 2>&1 | grep -E "MINED|GPUMEM|rror|Trace|Killed" | cut -c1-1500 | sed "s#^#[$NAME $(basename $HROOT)] #" ) 9> $pf.lock
      [ -f $pf ] || { echo "[$HROOT] no pairs"; exit 4; }; pa="--pairs $pf --thr q50"; fi
    OMP_NUM_THREADS=2 $P train_stitch.py --cache $TR --val_cache $VA --out $o --loss $LOSS $pa --variant $NAME --max_minutes 270 ${SMOKE:+--smoke --device cpu} >> $HROOT/$NAME/train.log 2>&1; r=$?
    grep -E "^(HEAD|RESUMED|VAL|SAVED)|time cap|rror|Trace" $HROOT/$NAME/train.log | tail -4 | sed "s#^#[$(basename $(dirname $HROOT))/$(basename $HROOT) $NAME] #" | cut -c1-420
    [ -n "$SMOKE" ] && [ -f $o ] && $P -c "
import importlib.util as u, torch
sp = u.spec_from_file_location('_distheads', '/scratch/js16012/baselines/distance/heads.py'); m = u.module_from_spec(sp); sp.loader.exec_module(m)
h, ck = m.load_head('$o', kind=None); x = torch.randn(2, 5, ck['din'], requires_grad=True); g = torch.randn(2, 1, ck['din'])
d = h.distance(x, g.expand_as(x)) ** 2; d.sum().backward(); print('HOOKOK', '$o', ck['din'], ck['enc_hash'], float(x.grad.abs().sum()) > 0)" 2>&1 | grep -v -i warn | tail -1
    exit $r ) < /dev/null & pids="$pids $!"; [ -n "$SMOKE" ] && wait $!
done < $UNITS
rc=0; for p in $pids; do wait $p || rc=1; done; echo "rc=$rc elapsed=${SECONDS}s"; exit $rc
