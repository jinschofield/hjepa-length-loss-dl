#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=cs,cpu_short
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --job-name=xs_build
#SBATCH --output=/scratch/js16012/tmp/bypass/swap_xenv/logs/%x_%j.out
# Dec 10: builds the cross-model swap queues (build_xswap_queue.py) for the four environments.  CPU, no rendering.
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=
cd /scratch/js16012/H-JEPA_official/h_jepa; rc=0
for e in ${ENVS:-ant cube pusht fourroom}; do
  /scratch/js16012/envs/hjepa/bin/python /scratch/js16012/tmp/bypass/swap_xenv/build_xswap_queue.py $e 2>&1 | grep -v -i "warn\|deprecat" | cut -c1-3000
  [ -s /scratch/js16012/tmp/bypass/swap_xenv/queues/${e}_xin.pt ] && [ -s /scratch/js16012/tmp/bypass/swap_xenv/queues/${e}_xout.pt ] || { echo "FAILED $e"; rc=1; }
done; echo "rc=$rc"; exit $rc
