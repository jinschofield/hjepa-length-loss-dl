#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=h200_cds,h200_public,a100_cds,l40s_public
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=05:00:00
#SBATCH --requeue
#SBATCH --job-name=xs_ant_gpu
#SBATCH --output=/scratch/js16012/tmp/bypass/swap_xenv/logs/%x_%j.out
# Dec 10 cross-model stored-set swap, AntMaze, full 50 tasks, training seed 42, planner seed 42.  GPU (EGL) like the unchanged baselines
# results/{l2o_fixed2,l2o_rand_uni}_fd2/ant_l2_seg/p42 (pack_eval.sbatch); EGL is immune to the OSMesa multi-chunk bug.  Two processes on one GPU:
# xswap_in = length-loss model + plain's stored set; xswap_out = plain model + length-loss stored set.  Resumes from finished chunks after a requeue.
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONUNBUFFERED=1
export MUJOCO_EGL_DEVICE_ID=${CUDA_VISIBLE_DEVICES%%,*}
case $(hostname -s) in gh107|ga042|gh125|gh113|ga039|ga035|ga020|gl026|ga036|gh101|gh102|gh106|gh109|gh111|gh112|gh114|gh118|gh119|gh120|gh121|gh131|gh132) echo "bad node $(hostname -s): resubmitting"; sbatch --job-name=xs_ant_gpu /scratch/js16012/tmp/bypass/swap_xenv/xs_ant_gpu.sbatch; exit 99;; esac   # same list as pack_eval.sbatch
H=$HJEPA_HOME; R=/scratch/js16012/H-JEPA_official; D=/scratch/js16012/tmp/bypass/swap_xenv; cd $R/h_jepa; SECONDS=0; pids=""
for spec in "l2o_rand_uni xswap_in ant_xin" "l2o_fixed2 xswap_out ant_xout"; do set -- $spec; T=$1_fd2; o=$H/results/$T/$2/p42; Q=$D/queues/$3.pt
  [ -f $o/metrics.yaml ] && { echo "done: $o"; continue; }; mkdir -p $o
  ( QUEUE_OVERRIDE=$Q /scratch/js16012/envs/hjepa/bin/python eval.py --config-name ant_l2_seg policy=$H/ckpts/ant/$T/seed42/${T}_object.ckpt seed=42 output.dir=$o 2>&1 \
      | grep --line-buffered -v -i "warn\|deprecat" | grep --line-buffered -E "success_rate|queue override|rror|Traceback|metrics|[Aa]bort|Killed|CUDA|EGL" | sed -u "s/^/[$2] /"; exit ${PIPESTATUS[0]} ) & pids="$pids $!"
done
( while sleep 600; do nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader | sed 's/^/[gpu] /'; done ) & mon=$!
rc=0; for p in $pids; do wait $p || rc=1; done; kill $mon 2>/dev/null
for t in l2o_rand_uni_fd2/xswap_in l2o_fixed2_fd2/xswap_out; do [ -f $H/results/$t/p42/metrics.yaml ] || rc=1; done
echo "rc=$rc elapsed=${SECONDS}s"; exit $rc
