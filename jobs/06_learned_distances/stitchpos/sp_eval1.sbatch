#!/bin/bash
#SBATCH --account=torch_pr_1492_general
#SBATCH --partition=l40s_public
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=07:59:00
#SBATCH --requeue
#SBATCH --job-name=sp_ev
#SBATCH --output=/scratch/js16012/tmp/bypass/stitchpos/logs/%x_%j.out
# Dec 17: one evaluation cell, planner seeds as parallel processes on ONE GPU (same call as podist/pack_eval_pod_dec13.sbatch and bm16 evalrun).
# Env: MODEL (twin = MODEL_fd2), ENVN, EVALCFG, TAGB (result dir = results/<MODEL>_fd2/<TAGB>_dc_<OUTK>), HEAD (path), OUTK, optional OVR (space-separated
# overrides), PSEEDS, LIBP (head library), KIND, POW (2), ONLY (unset = head term added), NSEED=1 for the nuisance wrapper. Finished seeds are skipped.
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONUNBUFFERED=1
export MUJOCO_EGL_DEVICE_ID=${CUDA_VISIBLE_DEVICES%%,*}
H=$HJEPA_HOME; R=/scratch/js16012/H-JEPA_official; T=${MODEL:?}_fd2; POLICY=$H/ckpts/${ENVN:?}/$T/seed42/${T}_object.ckpt; TAGB=${TAGB:-$EVALCFG}
export DISTCOST=${HEAD:?} DISTCOST_KIND=${KIND:-} DISTCOST_W=1 DISTCOST_POW=${POW:-2} DISTCOST_LIB=${LIBP:-/scratch/js16012/baselines/distance/heads.py}; [ -n "${ONLY:-}" ] && export DISTCOST_ONLY=$ONLY
echo "node $(hostname -s) restart ${SLURM_RESTART_COUNT:-0} | $MODEL $EVALCFG -> $T/${TAGB}_dc_${OUTK:?} | head $HEAD | lib $DISTCOST_LIB pow $DISTCOST_POW only ${DISTCOST_ONLY:-unset} | ovr [${OVR:-}] | seeds [${PSEEDS:-42 43 44}]"
[ -f $DISTCOST ] || { echo "no head $DISTCOST"; exit 4; }; grep -q DISTCOST $R/h_jepa/hierarchical_solver.py || { echo "solver not patched"; exit 6; }; [ -f $POLICY ] || { echo "no twin $T"; exit 5; }
/scratch/js16012/envs/hjepa/bin/python -c "
import sys, torch; sys.path.insert(0, '/scratch/js16012/baselines/distance'); import build_cache as B
want = torch.load(sys.argv[1], map_location='cpu', weights_only=False)['enc_hash']; have = B.enc_hash(torch.load(sys.argv[2], map_location='cpu', weights_only=False).get_level(2))
print('ENC OK' if want == have else 'ENC MISMATCH', want, have); sys.exit(0 if want == have else 7)" $DISTCOST $POLICY 2>&1 | grep -E "^ENC" ; [ ${PIPESTATUS[0]} -eq 0 ] || { echo "BLOCKED: head/twin encoder mismatch"; exit 7; }
cd $R/h_jepa; SECONDS=0; rc=0; pids=""
for s in ${PSEEDS:-42 43 44}; do o=$H/results/$T/${TAGB}_dc_${OUTK}/p$s; [ -f $o/metrics.yaml ] && { echo "done: p$s"; continue; }; mkdir -p $o
  ( export NUIS_SEED=$((1000 + s)); for attempt in 1 2 3; do /scratch/js16012/envs/hjepa/bin/python eval.py --config-name ${EVALCFG:?} policy=$POLICY seed=$s output.dir=$o ${OVR:-} 2>&1 | grep --line-buffered -v -i "warn\|deprecat" | grep --line-buffered -E "success_rate|distance cost|distance head|nuisance wrapper|rror|Traceback|[Aa]bort|Killed|CUDA|EGL" | sed -u "s/^/[$OUTK p$s] /" | cut -c1-260; r=${PIPESTATUS[0]}; [ $r -ne 134 ] && break; done; exit $r ) & pids="$pids $!"
done
for p in $pids; do wait $p || rc=1; done
echo "RESULT $T ${TAGB}_dc_${OUTK}: $(for s in ${PSEEDS:-42 43 44}; do grep -h ^success_rate $H/results/$T/${TAGB}_dc_${OUTK}/p$s/metrics.yaml 2>/dev/null | awk '{printf "%s ",$2}'; done) rc=$rc elapsed=${SECONDS}s"; exit $rc
