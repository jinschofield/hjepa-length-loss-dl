#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=a100_cds,l40s_public
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
# Dec 13 llqrl smoke: unit tests + 30-episode caches + tiny QRL heads for all 6 units (twin hash checks), then the planner with each smoke
# head on 2 tasks (planner seed 42) for 5 eval units in parallel, incl. FourRoom far overrides and Cube (EGL). Writes SMOKE_OK on success.
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1 RESUB=1 SMOKE=1
D=/scratch/js16012/tmp/bypass/llqrl; source $D/units.sh; rm -f $D/SMOKE_OK; SECONDS=0
case $(hostname -s) in gh107|ga042|gh125|gh113|ga039|ga035|ga020|gl026|ga036|gh101|gh102|gh106|gh109|gh111|gh112|gh114|gh118|gh119|gh120|gh121|gh131|gh132) echo "bad node $(hostname -s): resubmitting"; sbatch --job-name=${SLURM_JOB_NAME} "$0"; exit 99;; esac
rm -rf $H/distheads_llqrl_smoke $H/l3cache/llqrl_*_smoke_*.pt; for u in $UNITS_ALL; do urow $u; rm -rf $H/results/$TWIN/*_dc_qrl_smoke; done
bash $D/train.sbatch; r=$?; echo "SMOKE STEP train: rc=$r"; [ $r -eq 0 ] || { echo "SMOKE FAIL"; exit 1; }
FAR="load_eval_trajs_path=assets/eval_trajs/fourroom_far/fourroom_tp35_cross3_goal115_n50_d1.pt eval.goal_offset_steps=92 eval.eval_budget=322"
pids=""
( FULL=fourroom_l2o_rand_uni EVALCFG=fourroom_l2_seg bash $D/eval.sbatch 2>&1 | sed -u "s/^/[fr] /" ) & pids="$pids $!"
( FULL=fourroom_l2o_rand_uni EVALCFG=fourroom_l2_seg TAG=far_c3 OVERRIDES="$FAR" bash $D/eval.sbatch 2>&1 | sed -u "s/^/[frfar] /" ) & pids="$pids $!"
( FULL=l2o_rand_uni_ts43 EVALCFG=ant_l2_seg bash $D/eval.sbatch 2>&1 | sed -u "s/^/[ant43] /" ) & pids="$pids $!"
( FULL=pusht_l2o_fixed2 EVALCFG=pusht_l2_seg bash $D/eval.sbatch 2>&1 | sed -u "s/^/[pusht] /" ) & pids="$pids $!"
( FULL=cube_l2o_fixed2 EVALCFG=cube_l2_seg bash $D/eval.sbatch 2>&1 | sed -u "s/^/[cube] /" ) & pids="$pids $!"
for p in $pids; do wait $p || true; done
ok=1; for x in fourroom_l2o_rand_uni_fd2/fourroom_l2_seg fourroom_l2o_rand_uni_fd2/far_c3 l2o_rand_uni_ts43_fd2/ant_l2_seg pusht_l2o_fixed2_fd2/pusht_l2_seg cube_l2o_fixed2_fd2/cube_l2_seg; do
  f=$H/results/${x}_dc_qrl_smoke/p42/metrics.yaml; [ -f $f ] && echo "OK $x $(grep ^success_rate $f)" || { echo "MISSING $x"; ok=0; }; done
grep -h "eval_budget\|goal_offset" $H/results/fourroom_l2o_rand_uni_fd2/far_c3_dc_qrl_smoke/p42/eval_config.yaml 2>/dev/null
echo "elapsed ${SECONDS}s"; [ $ok = 1 ] && { date > $D/SMOKE_OK; echo "SMOKE PASS"; exit 0; } || { echo "SMOKE FAIL"; exit 1; }
