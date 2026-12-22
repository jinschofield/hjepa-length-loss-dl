#!/bin/bash
#SBATCH --account=torch_pr_1492_general
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/js16012/tmp/bypass/levelflat/logs/%x_%j.out
# Dec 17: CPU smoke of the pose cost in Push-T before any GPU run: one task, short budget, the real planner, each read-out and model.
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1 OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 CUDA_VISIBLE_DEVICES= SDL_VIDEODRIVER=dummy HJEPA_DEVICE=cpu
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa LD_LIBRARY_PATH=/scratch/js16012/tmp/osmesa_shim:/scratch/js16012/tmp/libgl_shim:$LD_LIBRARY_PATH
H=$HJEPA_HOME; R=/scratch/js16012/H-JEPA_official; cd $R/h_jepa; rc=0
for cell in pusht_l2o_fixed2:block pusht_l2o_fixed2:all pusht_l2o_rand_uni:block; do FULL=${cell%%:*}; PROBE=${cell##*:}; T=${FULL}_fd2; POLICY=$H/ckpts/pusht/$T/seed42/${T}_object.ckpt
  export POSCOST=$H/ckpts/pusht/$FULL/seed42/pose_probe_$PROBE.pt POSCOST_W=1; [ -f $POSCOST ] && [ -f $POLICY ] || { echo "FAIL missing file for $cell"; rc=1; continue; }
  o=/scratch/js16012/tmp/pose_smoke/$FULL.$PROBE; rm -rf $o; mkdir -p $o
  /scratch/js16012/envs/hjepa/bin/python eval.py --config-name pusht_l2_seg policy=$POLICY seed=42 output.dir=$o solver.solvers.level1.device=cpu solver.solvers.level2.device=cpu eval.num_eval=2 2>&1 | grep --line-buffered -v -i "warn\|deprecat" | grep --line-buffered -E "position cost|success_rate|rror|Traceback" | head -20 | sed -u "s/^/[$cell] /" | cut -c1-300 | tee $o/log.txt
  grep -q "position cost" $o/log.txt && [ -f $o/metrics.yaml ] || { echo "FAIL $cell"; rc=1; }
done
echo "rc=$rc $(date)"; exit $rc
