#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=h200_cds,h200_public,a100_cds,l40s_public
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=00:30:00
#SBATCH --job-name=tdist_gpusmoke
#SBATCH --output=/scratch/js16012/tmp/bypass/tdist/%x_%j.out
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1
H=$HJEPA_HOME; cd /scratch/js16012/H-JEPA_official/h_jepa; rm -rf /scratch/js16012/tmp/bypass/tdist/gsmoke
/scratch/js16012/envs/hjepa/bin/python train_l3.py --name gsmoke_resid --seed 42 --mode random --d_min 1 --d_max 3 --hist "1:0.34;2:0.33;3:0.33" --factored_lambda 0 --factored_mode resid --level 2 --config ant_hjepa_l2_seg --pretrained $H/ckpts/ant/ant_hjepa_l2/seed42/ant_hjepa_l2_object.ckpt --cache $H/l3cache/l1_train.pt --val_cache $H/l3cache/l1_val.pt --out_root /scratch/js16012/tmp/bypass/tdist/gsmoke --epochs 1 --steps_per_epoch 600 --log_every 100 --tdist_weight 1.0 2>&1 | grep -v -i "warn\|deprecat"
rc=${PIPESTATUS[0]}; nvidia-smi --query-gpu=name,memory.used --format=csv; echo "rc=$rc"; exit $rc
