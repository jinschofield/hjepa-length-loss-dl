#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=cs,cpu_short
#SBATCH --cpus-per-task=32
#SBATCH --mem=60G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/js16012/tmp/bypass/lenreach/%x_%j.out
# Dec 10 length-loss reachability test (prediction: tmp/bypass/lenloss_reach_prediction_dec10.md). Plain AntMaze evaluation (eval.py, ant_l2_seg,
# planner seed 42) with the read-only waypoint log; ONE PROCESS PER TASK (OSMesa multi-chunk bug), 16 at a time x 2 threads. PAIRS="arm:task ...".
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 CUDA_VISIBLE_DEVICES= SDL_VIDEODRIVER=dummy HJEPA_DEVICE=cpu
export HJEPA_MUJOCO_GL=osmesa MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa LD_LIBRARY_PATH=/scratch/js16012/tmp/osmesa_shim:/scratch/js16012/tmp/libgl_shim:$LD_LIBRARY_PATH
P=/scratch/js16012/envs/hjepa/bin/python; R=/scratch/js16012/tmp/bypass/lenreach; H=$HJEPA_HOME
cd /scratch/js16012/H-JEPA_official/h_jepa
for pr in ${PAIRS:?}; do
  A=${pr%%:*}; t=${pr##*:}
  while [ $(jobs -rp | wc -l) -ge 16 ]; do wait -n; done
  O=$R/runs/$A/t$(printf %02d $t); ls $O/wplog/*.pt >/dev/null 2>&1 && grep -q success_rate $O/log.txt 2>/dev/null && continue
  rm -rf $O; mkdir -p $O
  ( export HJEPA_SHARD=$t/50 HJEPA_WPLOG=$O/wplog HJEPA_WPLOG_ON=1 HJEPA_DIAG=$O/diag.jsonl
    $P eval.py --config-name ant_l2_seg policy=$H/ckpts/ant/$A/seed42/${A}_object.ckpt seed=42 output.dir=$O solver.solvers.level1.device=cpu solver.solvers.level2.device=cpu > $O/log.txt 2>&1; echo "$(date +%T) $A task $t rc $?" ) &
done
wait; echo "all done"
