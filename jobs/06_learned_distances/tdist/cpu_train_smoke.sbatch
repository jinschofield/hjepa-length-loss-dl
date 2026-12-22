#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=cs,cpu_short
#SBATCH --job-name=tdist_cpusmoke
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --output=/scratch/js16012/tmp/bypass/tdist/%x_%j.out
# CPU smoke of train_l3.py --tdist_weight: 1 epoch of 300 steps, residual + random lengths arm (the most code paths), FourRoom; magnitudes for calibration.
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES= TL_DEV=cpu
H=$HJEPA_HOME; cd /scratch/js16012/H-JEPA_official/h_jepa; rm -rf /scratch/js16012/tmp/bypass/tdist/smoke_ckpts
for W in ${WS:-0.1}; do
/scratch/js16012/envs/hjepa/bin/python train_l3.py --name smoke_td$W --seed 42 --mode random --d_min 1 --d_max 3 --hist "1:0.34;2:0.33;3:0.33" --factored_lambda 0 --factored_mode resid --level 2 --config fourroom_hjepa_l2_seg --pretrained $H/ckpts/fourroom/fourroom_hjepa_l2/seed42/fourroom_hjepa_l2_object.ckpt --cache $H/l3cache/fourroom_l1_val.pt --val_cache $H/l3cache/fourroom_l1_val.pt --out_root /scratch/js16012/tmp/bypass/tdist/smoke_ckpts --epochs 1 --steps_per_epoch 300 --log_every 50 --tdist_weight $W 2>&1 | grep -v -i "warn\|deprecat"
done; echo "rc=$?"
