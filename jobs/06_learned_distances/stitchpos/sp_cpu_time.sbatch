#!/bin/bash
#SBATCH --account=torch_pr_1492_general
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=16
#SBATCH --mem=110G
#SBATCH --time=03:00:00
#SBATCH --job-name=sp_cputime
#SBATCH --output=/scratch/js16012/tmp/bypass/stitchpos/logs/%x_%j.out
# Dec 17: CPU timing for head training without a GPU. Cube plain model: full neighbour mining on CPU (written to the real pairs path, under the same
# file lock as the GPU job, so no one mines it twice), then 2,000 training steps of the real head (batch 1024, real sizes) into smoke/cputime.
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1 NOXY=1 CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
P=/scratch/js16012/envs/hjepa/bin/python; D=/scratch/js16012/tmp/bypass/stitchpos; cd $D; SECONDS=0; read -r HROOT TR VA NAME LOSS ST < <(grep cube_l2o_fixed2 units_cube.txt)
echo "node $(hostname -s) cpus $SLURM_CPUS_PER_TASK device cpu"; mkdir -p $HROOT/stitch_pairs smoke/cputime; pf=$HROOT/stitch_pairs/pairs_l2.pt
( flock 9; [ -f $pf ] || $P mine_pairs.py --space l2 --cache $TR --out $pf --device cpu --dchunk 100000 2>&1 | grep -E "MINED|rror|Trace|Killed" | cut -c1-600 ) 9> $pf.lock
echo "mining done at ${SECONDS}s"; [ -f $pf ] || exit 4; t0=$SECONDS; rm -f smoke/cputime/head.pt*
$P train_stitch.py --cache $TR --val_cache $VA --out smoke/cputime/head.pt --loss exp --pairs $pf --thr q50 --variant cputime --steps 2000 --log_every 500 --device cpu 2>&1 | grep -E "^(HEAD|VAL|SAVED|DATA)|it |step|rror|Trace" | cut -c1-300 | tail -12
echo "TIMING 2000 steps in $((SECONDS - t0))s (includes cache load and validation) | total ${SECONDS}s"
