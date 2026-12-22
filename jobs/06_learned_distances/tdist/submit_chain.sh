#!/bin/bash
# Dec 13: (re)submit tdist training -> twins -> evals (+ farplan), avoiding the bad H200 nodes by partition (--exclude is rejected here) so no job resubmits itself (that broke afterok).
XE=--partition=a100_cds,l40s_public
cd /scratch/js16012/tmp/bypass/tdist; B=/scratch/js16012/tmp/bypass; X=--partition=a100_cds,l40s_public
A_ANT="l2o_fixed2_td1 l2o_rand_uni_td1 l2o_fact_fixed2_resid_td1 l2o_fact_uni_resid_td1"; A_FR="fourroom_l2o_fixed2_td1 fourroom_l2o_rand_uni_td1 fourroom_l2o_fact_fixed2_resid_td1 fourroom_l2o_fact_uni_resid_td1"
ta=$(sbatch --parsable $X --job-name=td_train_ant --export=ALL,ENVDIR=ant,SPECS=$PWD/specs_ant.txt pack_train_multi.sbatch)
tf=$(sbatch --parsable $X --job-name=td_train_fourroom --export=ALL,ENVDIR=fourroom,SPECS=$PWD/specs_fourroom.txt pack_train_multi.sbatch)
echo "=== resubmit $(date)" >> jobs.txt; echo "train $ta $tf" >> jobs.txt
tw_a=$(sbatch --parsable --job-name=td_twins_ant --dependency=afterok:$ta --export=ALL,ENV=ant,ARMS="$A_ANT" twins.sbatch)
tw_f=$(sbatch --parsable --job-name=td_twins_fr --dependency=afterok:$tf --export=ALL,ENV=fourroom,ARMS="$A_FR" twins.sbatch)
echo "twins $tw_a $tw_f" >> jobs.txt
FROV="load_eval_trajs_path=assets/eval_trajs/fourroom_far/fourroom_tp35_cross3_goal115_n50_d1.pt eval.goal_offset_steps=92 eval.eval_budget=322"
for a in $A_ANT; do
  j1=$(sbatch --parsable $XE --job-name=te_${a}_n --dependency=afterok:$tw_a --export=ALL,ENV=ant,FULL=$a,EVALCFG=ant_l2_seg,TAG=ant_l2_seg $B/pack_eval_tag.sbatch)
  j2=$(sbatch --parsable $XE --job-name=te_${a}_d5 --dependency=afterok:$tw_a --export=ALL,ENV=ant,FULL=$a,EVALCFG=ant_l2_seg_d5,TAG=ant_l2_seg_d5 $B/pack_eval_tag.sbatch)
  j3=$(sbatch --parsable --job-name=tfp_${a} --dependency=afterok:$ta --export=ALL,ENVN=ant,TAG=td_$a,ARMS=$a farplan_one.sbatch)
  echo "eval $a $j1 $j2 farplan $j3" >> jobs.txt
done
for a in $A_FR; do
  j1=$(sbatch --parsable $XE --job-name=te_${a}_n --dependency=afterok:$tw_f --export=ALL,ENV=fourroom,FULL=$a,EVALCFG=fourroom_l2_seg,TAG=fourroom_l2_seg $B/pack_eval_tag.sbatch)
  j2=$(sbatch --parsable $XE --job-name=te_${a}_c3 --dependency=afterok:$tw_f --export=ALL,ENV=fourroom,FULL=$a,EVALCFG=fourroom_l2_seg,TAG=gpu_c3,OVERRIDES="$FROV" $B/pack_eval_tag.sbatch)
  j3=$(sbatch --parsable --job-name=tfp_${a} --dependency=afterok:$tf --export=ALL,ENVN=fourroom,TAG=td_$a,ARMS=$a farplan_one.sbatch)
  echo "eval $a $j1 $j2 farplan $j3" >> jobs.txt
done
echo "submitted all" >> jobs.txt
