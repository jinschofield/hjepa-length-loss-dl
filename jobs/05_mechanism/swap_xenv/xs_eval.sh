#!/bin/bash
# Dec 10 cross-model stored-set swap: one array task = one condition x one shard of the 50 tasks (training seed 42, planner seed 42).
# Called by xs_<env>.sbatch with ENV PLAIN LL EVALCFG K [SMOKE ONE_PER_PROC].  idx = SLURM_ARRAY_TASK_ID: cond = idx / K (0 = xin: length-loss model
# with the plain model's stored set; 1 = xout: plain model with the length-loss model's stored set), shard = idx % K (tasks shard, shard+K, ...).
# Same evaluation as the unchanged CPU baselines (cpu_eval_wp.sbatch: <env>_l2_seg, CPU solvers, 16 threads, waypoint log on); only QUEUE_OVERRIDE differs.
# Per-task generator reseeding (planning_eval.py: seed + chunk start) makes a task's result independent of the sharding.
# ONE_PER_PROC=1: a fresh python process per task (AntMaze on CPU: the OSMesa multi-chunk bug corrupts every chunk after the first in one process).
# SMOKE=1: K=25, shard 0 only = tasks 0 and 25, output tag smk_<tag>; fails unless the override was loaded with the right shape and both tasks wrote chunks.
set -o pipefail
export HJEPA_WPLOG_ON=1 HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1 OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 CUDA_VISIBLE_DEVICES= SDL_VIDEODRIVER=dummy HJEPA_DEVICE=cpu
export LD_LIBRARY_PATH=/scratch/js16012/tmp/libgl_shim:$LD_LIBRARY_PATH
case $ENV in cube|scene|ant) export HJEPA_MUJOCO_GL=osmesa MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa LD_LIBRARY_PATH=/scratch/js16012/tmp/osmesa_shim:$LD_LIBRARY_PATH;; esac
H=$HJEPA_HOME; R=/scratch/js16012/H-JEPA_official; D=/scratch/js16012/tmp/bypass/swap_xenv; idx=${SLURM_ARRAY_TASK_ID:?}
if [ "${SMOKE:-0}" = 1 ]; then K=25; cond=$idx; shard=0; pfx=smk_; else cond=$((idx / K)); shard=$((idx % K)); pfx=; fi
case $cond in 0) FULL=$LL; TAG=${pfx}xswap_in; Q=$D/queues/${ENV}_xin.pt;; 1) FULL=$PLAIN; TAG=${pfx}xswap_out; Q=$D/queues/${ENV}_xout.pt;; *) echo "bad idx $idx"; exit 2;; esac
[ -s $Q ] || { echo "no queue $Q"; exit 2; }
T=${FULL}_fd2; POLICY=$H/ckpts/$ENV/$T/seed42/${T}_object.ckpt; o=$H/results/$T/$TAG/p42; [ -f $POLICY ] || { echo "twin missing: $POLICY"; exit 2; }
export QUEUE_OVERRIDE=$Q HJEPA_WPLOG=$o/wplog; unset QUEUE_OVERRIDE_PARTS; mkdir -p $o; cd $R/h_jepa; SECONDS=0; log=$D/logs/run_${ENV}_${TAG}_${idx}_${SLURM_JOB_ID}.txt; : > $log
run(){ HJEPA_SHARD=$1 /scratch/js16012/envs/hjepa/bin/python eval.py --config-name $EVALCFG policy=$POLICY seed=42 output.dir=$o solver.solvers.level1.device=cpu solver.solvers.level2.device=cpu 2>&1 \
        | grep --line-buffered -v -i "warn\|deprecat" | tee -a $log | grep --line-buffered -E "success_rate|queue override|rror|Traceback|shard|Killed"; }
echo "env=$ENV cond=$cond model=$FULL tag=$TAG shard=$shard/$K queue=$Q one_per_proc=${ONE_PER_PROC:-0}"
mine=$(seq $shard $K 49); rc=0
if [ "${ONE_PER_PROC:-0}" = 1 ]; then for c in $mine; do run $c/50 || rc=1; done; else run $shard/$K || rc=1; fi
miss=0; for c in $mine; do [ -s $o/chunks/$(printf 'tasks_%03d-%03d.json' $c $((c+1))) ] || miss=$((miss+1)); done
grep -q "queue override: level 2" $log || { echo "override NOT loaded"; rc=3; }
[ $miss -eq 0 ] || { echo "$miss task(s) of this shard missing"; rc=4; }
echo "rc=$rc elapsed=${SECONDS}s"; exit $rc
