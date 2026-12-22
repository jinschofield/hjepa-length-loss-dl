#!/bin/bash
# Dec 14: DROID 2x2 (plain / length loss / residual / both) at six training seeds. Pre-registration: droid_seeds_prediction_dec14.md.
# 5 packed trainings (3 seeds per GPU) + 5 packed evals (3 models x planner seeds 1-3, afterany) + 1 recheck eval of two old models.
B=/scratch/js16012/tmp/bypass; ACC=torch_pr_236_cds; H=/scratch/js16012/hjepa_home; LOG=$B/droid_seeds_dec14_jobs.txt
DR="--level 2 --config droid_hjepa_l2_seg --pretrained $H/ckpts/droid/droid_hjepa_l2/seed1/droid_hjepa_l2_object.ckpt --cache $H/l3cache/droid_l1_train.pt --val_cache $H/l3cache/droid_l1_val.pt --out_root $H/ckpts/droid --epochs 5 --steps_per_epoch 20000 --ckpt_every 2500 --idm_coeff 50 --action_sigreg_coeff 0.005"
FIX="--mode fixed --stride 3"; UNI="--mode random --d_min 2 --d_max 4 --hist 2:0.34;3:0.33;4:0.33"; RES="--factored_lambda 0 --factored_mode resid"
declare -A A=( [droid_l2o_fixed3_idm]="$FIX $DR" [droid_l2o_rand_uni_idm]="$UNI $DR" [droid_l2o_fact_fixed3_resid_idm]="$FIX $DR $RES" [droid_l2o_fact_uni_resid_idm]="$UNI $DR $RES" )
sfx(){ [ $1 = 42 ] && echo "" || echo _ts$1; }
sub(){ # base seeds
  local base=$1 seeds="$2"; J=$(sbatch --parsable --account=$ACC --time=06:00:00 --job-name=pk_${base}_$(echo $seeds | tr ' ' '-') --export=ALL,ENVDIR=droid,BASE=$base,SEEDS="$seeds",ARGS="${A[$base]}" $B/pack_train.sbatch)
  M=""; for s in $seeds; do M="$M $base$(sfx $s)"; done
  E=$(sbatch --parsable --account=$ACC --dependency=afterany:$J --job-name=pe_${base}_$(echo $seeds | tr ' ' '-') --export=ALL,MODELS="$M" $B/pack_droid_eval.sbatch)
  echo "$(date +%F_%T) train $J eval $E | $base seeds $seeds | ARGS ${A[$base]}" | tee -a $LOG; }
sub droid_l2o_fact_fixed3_resid_idm "42 43 44"
[ "${FIRST_ONLY:-0}" = 1 ] && exit 0
for base in droid_l2o_fact_fixed3_resid_idm droid_l2o_fixed3_idm droid_l2o_rand_uni_idm droid_l2o_fact_uni_resid_idm; do sub $base "45 46 47"; done
E=$(sbatch --parsable --account=$ACC --job-name=pe_droid_recheck --export=ALL,SUB=droid_l2_recheck,MODELS="droid_l2o_fixed3_idm droid_l2o_fact_uni_resid_idm" $B/pack_droid_eval.sbatch)
echo "$(date +%F_%T) recheck eval $E (fixed3_idm, fact_uni_resid_idm seed 42 -> droid_l2_recheck)" | tee -a $LOG
