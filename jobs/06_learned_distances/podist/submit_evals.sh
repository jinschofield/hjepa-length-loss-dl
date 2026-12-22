#!/bin/bash
# Dec 13: train job + 9 eval jobs (afterok train). Run once. Writes job ids to jobs.txt.
D=/scratch/js16012/tmp/bypass/podist; cd $D; H=/scratch/js16012/hjepa_home
echo "evals submitted (heads present, no dependency)" | tee -a jobs.txt
sub() { local name=$1; shift; j=$(env "$@" sbatch --parsable --partition=a100_cds,l40s_public --job-name=$name --export=ALL pack_eval_pod_dec13.sbatch); echo "$name $j" | tee -a jobs.txt; }
FR="load_eval_trajs_path=assets/eval_trajs/fourroom_far/fourroom_tp35_cross3_goal115_n50_d1.pt,eval.goal_offset_steps=92,eval.eval_budget=322"
for k in podreg podsig; do
  sub pe_ant_$k ENV=ant FULL=l2o_fixed2 EVALCFG=ant_l2_seg KIND=$k HEAD=$H/distheads/ant/s42/$k/head.pt
  sub pe_antd5_$k ENV=ant FULL=l2o_fixed2 EVALCFG=ant_l2_seg_d5 KIND=$k HEAD=$H/distheads/ant/s42/$k/head.pt
  sub pe_fr_$k ENV=fourroom FULL=fourroom_l2o_fixed2 EVALCFG=fourroom_l2_seg KIND=$k HEAD=$H/distheads/fourroom/s42/$k/head.pt
  sub pe_frfar_$k ENV=fourroom FULL=fourroom_l2o_fixed2 EVALCFG=fourroom_l2_seg TAG=far_c3 KIND=$k HEAD=$H/distheads/fourroom/s42/$k/head.pt OV="$FR"
done
sub pe_ant_qrl ENV=ant FULL=l2o_fixed2 EVALCFG=ant_l2_seg KIND=qrl HEAD=$H/distheads/ant/s42/qrl/head.pt
