#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=cs,cpu_short
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/js16012/tmp/bypass/tdist/%x_%j.out
# held-length-2 twins of the tdist arms (ENV, ARMS)
export HJEPA_HOME=/scratch/js16012/hjepa_home CUDA_VISIBLE_DEVICES= CKPT_SEED=42 HJEPA_CKPT_ENV=${ENV:?}
H=$HJEPA_HOME; rc=0
for A in ${ARMS:?}; do [ -f $H/ckpts/$ENV/${A}_fd2/seed42/${A}_fd2_object.ckpt ] && continue
  /scratch/js16012/envs/hjepa/bin/python /scratch/js16012/H-JEPA_official/h_jepa/make_forced_dur.py $A ${A}_fd2 2 || rc=1; done
echo "rc=$rc"; exit $rc
