#!/bin/bash
#SBATCH --account=torch_pr_1492_general
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=16
#SBATCH --mem=60G
#SBATCH --time=06:00:00
#SBATCH --job-name=sp_droidcpuh
#SBATCH --output=/scratch/js16012/tmp/bypass/stitchpos/logs/%x_%j.out
# Dec 17: DROID heads on CPU (no GPU wait) for model M (default droid_l2o_fact_uni_resid_idm; _ts43 / _ts44 = training seeds 43 / 44), on that model's
# OWN level-2 latents. Same commands and hyperparameters as sp_droid.sbatch; the ONLY difference is --device cpu. Mining is timed. Heads in turn:
# sp (stitched, if pairs exist), qrl, podexp, podreg. Every step skips finished output, so a retry continues. heads/DONE gates the GPU planner job.
export PYTHONUNBUFFERED=1 TMPDIR=/scratch/js16012/tmp HJEPA_HOME=/scratch/js16012/hjepa_home HJEPA_CODE=/scratch/js16012/H-JEPA_official/h_jepa NOXY=1 CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
H=$HJEPA_HOME; P=/scratch/js16012/envs/hjepa/bin/python; D=/scratch/js16012/tmp/bypass/stitchpos; M=${M:-droid_l2o_fact_uni_resid_idm}; O=$H/distheads_sp/$M; TR=$O/cache/train.pt; VA=$O/cache/val.pt; mkdir -p $O/heads $O/stitch_pairs $O/cache; SECONDS=0
echo "node $(hostname -s) cpus $SLURM_CPUS_PER_TASK DEVICE cpu (nothing else differs from the GPU job) | $M"; pf=$O/stitch_pairs/pairs_l2.pt
for sp in val train; do o=$O/cache/$sp.pt; [ -f $o ] || ( cd /scratch/js16012/H-JEPA_official/h_jepa; $P /scratch/js16012/baselines/distance/build_cache.py --model $H/ckpts/droid/$M/seed42/${M}_object.ckpt --twin $H/ckpts/droid/${M}_fd3/seed42/${M}_fd3_object.ckpt --l1 $H/l3cache/droid_l1_$sp.pt --out $o --device cpu 2>&1 | grep -v -i "warn\|deprecat" | tail -2 ); [ -f $o ] || { echo "BLOCKED: no cache $o"; exit 4; }; done; echo "caches at ${SECONDS}s"; cd $D
( flock 9; [ -f $pf ] || $P mine_pairs.py --space l2 --cache $TR --out $pf --K 1 --anchor_stride 4 --device cpu --dchunk 100000 2>&1 | grep -E "MINED|rror|Trace|Killed" | cut -c1-2500 ) 9> $pf.lock
[ -f $pf ] || { echo "BLOCKED: mining failed"; exit 4; }; echo "MINING done at ${SECONDS}s"
[ -f $pf.quality.json ] || $P droid_stitch.py --quality $pf 2>&1 | grep -E "QUALITY|rror|Trace" | cut -c1-1200
np=$($P -c "import json; print(json.load(open('$pf.json'))['stats']['q50']['n'])"); echo "q50 pairs: $np"; rc=0
if [ "$np" -gt 0 ]; then $P droid_stitch.py --rep l2 --train_cache $TR --val_cache $VA --out $O/heads/sp_s42 --pairs $pf --device cpu 2>&1 | grep -E "^(DATA|VAL)|already|rror|Trace|Killed" | sed "s/^/[sp] /" | cut -c1-900; echo "sp at ${SECONDS}s"; else echo "NO STITCHED PAIRS under q50: stitched head not trained"; fi
for k in qrl podreg; do [ $k = podreg ] && { $P droid_stitch.py --rep l2 --train_cache $TR --val_cache $VA --out $O/heads/podexp_s42 --device cpu 2>&1 | grep -E "^(DATA|VAL)|already|rror|Trace|Killed" | sed "s/^/[podexp] /" | cut -c1-900; echo "podexp at ${SECONDS}s"; }
  [ -f $O/heads/${k}_s42.json ] || $P /scratch/js16012/tmp/bypass/droid16/code/train_droid_ood.py --kind $k --rep l2 --steps 50000 --seed 42 --out $O/heads/${k}_s42 --max_minutes 200 --train_cache $TR --val_cache $VA --device cpu 2>&1 | grep -E "^(DATA|VAL|DONE)|time cap|NONFINITE|rror|Trace|Killed" | sed "s/^/[$k] /" | cut -c1-900; echo "$k at ${SECONDS}s"; done
for k in sp podexp qrl podreg; do [ -f $O/heads/${k}_s42.pt ] && $P /scratch/js16012/tmp/bypass/droid16/code/check_head.py $O/heads/${k}_s42.pt $H/ckpts/droid/${M}_fd3/seed42/${M}_fd3_object.ckpt 2>&1 | grep -E "HEAD OK|rror|Trace" | cut -c1-200; done
[ -f $O/heads/podexp_s42.json ] && [ -f $O/heads/qrl_s42.json ] && [ -f $O/heads/podreg_s42.json ] && date > $O/heads/DONE || rc=1
echo "rc=$rc elapsed=${SECONDS}s"; exit $rc
