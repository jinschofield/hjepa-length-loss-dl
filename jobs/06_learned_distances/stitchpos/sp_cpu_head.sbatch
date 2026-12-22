#!/bin/bash
#SBATCH --account=torch_pr_1492_general
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=16
#SBATCH --mem=110G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --job-name=sp_cpuhead
#SBATCH --output=/scratch/js16012/tmp/bypass/stitchpos/logs/%x_%j.out
# Dec 17: ONE stitched-positive head on CPU (no GPU wait). Line LINE of units_cpu.txt. Same code path, seed, steps, batch and hyperparameters as the
# GPU heads (sp_multi.sbatch); the ONLY difference is --device cpu (mining too, in chunks of 100,000 states). Measured: 22 steps/s on 16 CPUs
# (job 26927073), so 300,000 steps take about 3.8 h; the trainer resumes from <out>.resume on a retry. An .owner file stops a second job on the same head.
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1 NOXY=1 CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
P=/scratch/js16012/envs/hjepa/bin/python; D=/scratch/js16012/tmp/bypass/stitchpos; cd $D; SECONDS=0; read -r HROOT TR VA NAME LOSS ST < <(sed -n "${LINE:?}p" units_cpu.txt)
echo "node $(hostname -s) cpus $SLURM_CPUS_PER_TASK DEVICE cpu (GPU heads: cuda; nothing else differs) restart ${SLURM_RESTART_COUNT:-0} | $HROOT $NAME"; o=$HROOT/$NAME/head.pt; [ -f $o ] && { echo "done: $o"; exit 0; }
mkdir -p $HROOT/$NAME $HROOT/stitch_pairs; pf=$HROOT/stitch_pairs/pairs_l2.pt; pa=""
if [ $ST = l2 ]; then ( flock 9; [ -f $pf ] || $P mine_pairs.py --space l2 --cache $TR --out $pf --device cpu --dchunk 100000 2>&1 | grep -E "MINED|rror|Trace|Killed" | cut -c1-1500 ) 9> $pf.lock; [ -f $pf ] || { echo "no pairs"; exit 4; }; pa="--pairs $pf --thr q50"; fi
echo "mining done at ${SECONDS}s"
$P train_stitch.py --cache $TR --val_cache $VA --out $o --loss $LOSS $pa --variant $NAME --max_minutes ${MAXMIN:-345} --device cpu >> $HROOT/$NAME/train.log 2>&1; r=$?
grep -E "^(HEAD|RESUMED|VAL|SAVED|OWNED)|time cap|rror|Trace" $HROOT/$NAME/train.log | tail -5 | cut -c1-420; [ -f $o ] || r=1; echo "rc=$r elapsed=${SECONDS}s"; exit $r
