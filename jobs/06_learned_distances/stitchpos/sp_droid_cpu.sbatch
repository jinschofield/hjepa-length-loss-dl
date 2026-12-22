#!/bin/bash
#SBATCH --account=torch_pr_1492_general
#SBATCH --job-name=sp_droidcpu
#SBATCH --cpus-per-task=16
#SBATCH --mem=100G
#SBATCH --time=03:50:00
#SBATCH --output=/scratch/js16012/tmp/bypass/stitchpos/logs/%x_%j.out
# Dec 17: DROID FULL model (droid_l2o_fact_uni_resid_idm): level-2 latent caches on CPU (as the DROID agent's smoke_cpu.sbatch does for the plain
# model), then a CPU smoke of mining + stitched head + QRL head on these caches.
export PYTHONUNBUFFERED=1 TMPDIR=/scratch/js16012/tmp HJEPA_HOME=/scratch/js16012/hjepa_home HJEPA_CODE=/scratch/js16012/H-JEPA_official/h_jepa OMP_NUM_THREADS=16 CUDA_VISIBLE_DEVICES= NOXY=1
H=$HJEPA_HOME; P=/scratch/js16012/envs/hjepa/bin/python; D=/scratch/js16012/tmp/bypass/stitchpos; M=droid_l2o_fact_uni_resid_idm; O=$H/distheads_sp/$M; mkdir -p $O/cache; SM=$D/smoke/droidfull; mkdir -p $SM; SECONDS=0; rc=0
cd /scratch/js16012/H-JEPA_official/h_jepa
for sp in val train; do o=$O/cache/$sp.pt; [ -f $o ] || $P /scratch/js16012/baselines/distance/build_cache.py --model $H/ckpts/droid/$M/seed42/${M}_object.ckpt --twin $H/ckpts/droid/${M}_fd3/seed42/${M}_fd3_object.ckpt --l1 $H/l3cache/droid_l1_$sp.pt --out $o --device cpu 2>&1 | grep -v -i "warn\|deprecat" | tail -3; [ -f $o ] || rc=1; echo "cache $sp at ${SECONDS}s"; done
[ $rc = 0 ] || exit 4; cd $D
$P mine_pairs.py --space l2 --cache $O/cache/train.pt --out $SM/pairs.pt --K 1 --anchor_stride 4 --max_episodes 300 --device cpu --dchunk 6000 2>&1 | grep -E "MINED|rror|Trace|Killed" | cut -c1-700
$P droid_stitch.py --rep l2 --train_cache $O/cache/train.pt --val_cache $O/cache/val.pt --out $SM/sp_s42 --pairs $SM/pairs.pt --thr q90 --smoke --device cpu 2>&1 | grep -E "^(DATA|VAL)|rror|Trace|Killed" | cut -c1-300
$P droid_stitch.py --rep l2 --train_cache $O/cache/train.pt --val_cache $O/cache/val.pt --out $SM/podexp_s42 --smoke --device cpu 2>&1 | grep -E "^(DATA|VAL)|rror|Trace|Killed" | cut -c1-300
$P /scratch/js16012/tmp/bypass/droid16/code/train_droid_ood.py --kind qrl --rep l2 --out $SM/qrl_s42 --smoke --device cpu --train_cache $O/cache/train.pt --val_cache $O/cache/val.pt 2>&1 | grep -E "^(DATA|VAL|DONE)|rror|Trace|Killed" | cut -c1-300
for k in sp podexp qrl; do $P /scratch/js16012/tmp/bypass/droid16/code/check_head.py $SM/${k}_s42.pt $H/ckpts/droid/${M}_fd3/seed42/${M}_fd3_object.ckpt 2>&1 | grep -E "HEAD OK|rror|Trace" | cut -c1-300; done
echo "rc=$rc elapsed=${SECONDS}s"
