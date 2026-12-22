#!/bin/bash
#SBATCH --account=torch_pr_1492_general
#SBATCH --partition=l40s_public
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=110G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --job-name=sp_droid_F
#SBATCH --output=/scratch/js16012/tmp/bypass/stitchpos/logs/%x_%j.out
# Dec 17: DROID FULL model (droid_l2o_fact_uni_resid_idm) level-2 latents: cross-episode neighbour mining (training episodes, K = 1 level-1 step,
# anchors every 4th state, tau = q50 of the 1-step distance), neighbour-quality proxies, then heads on ONE GPU: sp_exp (stitched; only if pairs exist),
# podexp (no stitching), qrl and podreg (the DROID agent's trainer, 50,000 updates as its plain-model heads). Ranking metrics = train_droid.evaluate().
export PYTHONUNBUFFERED=1 TMPDIR=/scratch/js16012/tmp HJEPA_HOME=/scratch/js16012/hjepa_home HJEPA_CODE=/scratch/js16012/H-JEPA_official/h_jepa OMP_NUM_THREADS=2 NOXY=1
H=$HJEPA_HOME; P=/scratch/js16012/envs/hjepa/bin/python; D=/scratch/js16012/tmp/bypass/stitchpos; M=${M:-droid_l2o_fact_uni_resid_idm}; O=$H/distheads_sp/$M; TR=$O/cache/train.pt; VA=$O/cache/val.pt; mkdir -p $O/heads $O/stitch_pairs; cd $D; SECONDS=0
echo "node $(hostname -s) restart ${SLURM_RESTART_COUNT:-0}"; pf=$O/stitch_pairs/pairs_l2.pt
mkdir -p $O/cache; for sp in val train; do o=$O/cache/$sp.pt; [ -f $o ] || ( cd /scratch/js16012/H-JEPA_official/h_jepa; $P /scratch/js16012/baselines/distance/build_cache.py --model $H/ckpts/droid/$M/seed42/${M}_object.ckpt --twin $H/ckpts/droid/${M}_fd3/seed42/${M}_fd3_object.ckpt --l1 $H/l3cache/droid_l1_$sp.pt --out $o 2>&1 | grep -v -i "warn\|deprecat" | tail -2 ); [ -f $o ] || { echo "BLOCKED: no cache $o"; exit 4; }; done; echo "caches at ${SECONDS}s"
[ -f $pf ] || $P mine_pairs.py --space l2 --cache $TR --out $pf --K 1 --anchor_stride 4 2>&1 | grep -E "MINED|GPUMEM|rror|Trace|Killed" | cut -c1-2500
[ -f $pf ] || { echo "BLOCKED: mining failed"; exit 4; }; echo "mining done at ${SECONDS}s"
[ -f $pf.quality.json ] || $P droid_stitch.py --quality $pf 2>&1 | grep -E "QUALITY|rror|Trace" | cut -c1-1200
np=$($P -c "import json; print(json.load(open('$pf.json'))['stats']['q50']['n'])"); echo "q50 pairs: $np"; pids=""
if [ "$np" -gt 0 ]; then ( $P droid_stitch.py --rep l2 --train_cache $TR --val_cache $VA --out $O/heads/sp_s42 --pairs $pf 2>&1 | grep -E "^(DATA|VAL)|rror|Trace|Killed" | sed "s/^/[sp] /" | cut -c1-900 ) & pids="$pids $!"; else echo "NO STITCHED PAIRS under q50: stitched head not trained"; fi
( $P droid_stitch.py --rep l2 --train_cache $TR --val_cache $VA --out $O/heads/podexp_s42 2>&1 | grep -E "^(DATA|VAL)|rror|Trace|Killed" | sed "s/^/[podexp] /" | cut -c1-900 ) & pids="$pids $!"
for k in qrl podreg; do [ -f $O/heads/${k}_s42.json ] && continue; ( $P /scratch/js16012/tmp/bypass/droid16/code/train_droid_ood.py --kind $k --rep l2 --steps 50000 --seed 42 --out $O/heads/${k}_s42 --max_minutes 200 --train_cache $TR --val_cache $VA 2>&1 | grep -E "^(DATA|VAL|DONE)|time cap|NONFINITE|rror|Trace|Killed" | sed "s/^/[$k] /" | cut -c1-900 ) & pids="$pids $!"; done
rc=0; for p in $pids; do wait $p || rc=1; done
for k in sp podexp qrl podreg; do [ -f $O/heads/${k}_s42.pt ] && CUDA_VISIBLE_DEVICES= $P /scratch/js16012/tmp/bypass/droid16/code/check_head.py $O/heads/${k}_s42.pt $H/ckpts/droid/${M}_fd3/seed42/${M}_fd3_object.ckpt 2>&1 | grep -E "HEAD OK|rror|Trace" | cut -c1-200; done
[ -f $O/heads/podexp_s42.json ] && [ -f $O/heads/qrl_s42.json ] && [ -f $O/heads/podreg_s42.json ] && date > $O/heads/DONE
echo "heads done at ${SECONDS}s rc=$rc"
# Planner cost (Dec 17, the DROID agent's proven path t4_eval.sbatch): the model's fd3 twin plans the 16 DROID clips with the head added to the level-2
# cost (weight 1, POW 2), planner seeds 1-3 as three processes, cells in turn. Output: results/droid/<M>_fd3/droid_l2_dcsp_<k>/p<s>/eval.csv.
T=${M}_fd3; POL=$H/ckpts/droid/$T/seed42/${T}_object.ckpt; cd /scratch/js16012/H-JEPA_official/h_jepa; grep -q "DISTCOST hook" hierarchical_solver.py || { echo "BLOCKED: solver not patched"; exit 6; }
ev(){ $P eval.py --config-name droid_l2 policy=$POL seed=$1 output.dir=$2 hydra.run.dir=$2/hydra $3 2>&1 | grep --line-buffered -v -i "warn\|deprecat" | grep --line-buffered -E "episodes in|distance cost|distance head|rror|Traceback|Killed|CUDA"; return ${PIPESTATUS[0]}; }
first=1
for k in ${EVK:-sp podexp qrl podreg}; do hp=$O/heads/${k}_s42.pt; [ -f $hp ] || { echo "no head $k: not evaluated"; continue; }; kd=$k; case $k in sp|podexp) kd=podreg;; esac
  export DISTCOST=$hp DISTCOST_KIND=$kd DISTCOST_W=1 DISTCOST_POW=2 DISTCOST_ONLY=0 DISTCOST_LEVEL=2 DISTCOST_LIB=/scratch/js16012/baselines/distance_droid/code/heads.py OMP_NUM_THREADS=4; tag=droid_l2_dcsp_$k
  if [ $first = 1 ]; then first=0; o=$D/smoke/droidgpu_$M; rm -rf $o; mkdir -p $o; ev 1 $o num_eval=1 > $o/log.txt; r=$?; sed 's/^/[smoke] /' $o/log.txt | cut -c1-300
    { [ $r -eq 0 ] && [ -f $o/eval.csv ] && grep -q "distance cost: level 2 weight 1.0 pow 2.0" $o/log.txt; } || { echo "BLOCKED: planner-cost GPU smoke failed rc=$r"; exit 7; }; fi
  pids=""; for s in 1 2 3; do o=$H/results/droid/$T/$tag/p$s; [ -f $o/eval.csv ] && continue; mkdir -p $o; ( ev $s $o "" | sed -u "s/^/[$tag p$s] /" | cut -c1-300; exit ${PIPESTATUS[0]} ) & pids="$pids $!"; done
  for p in $pids; do wait $p || rc=1; done
  for s in 1 2 3; do f=$H/results/droid/$T/$tag/p$s/eval.csv; [ -f $f ] && echo "RESULT [$T $tag p$s] end_distance $(sed -n 2p $f | cut -d, -f1)" || rc=1; done; echo "done $tag at ${SECONDS}s"; done
[ $rc = 0 ] && date > $O/heads/EVDONE
echo "rc=$rc elapsed=${SECONDS}s"; exit $rc
