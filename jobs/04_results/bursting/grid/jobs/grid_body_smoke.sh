# Dec 11. Body of grid_smoke.sbatch: every path of the grid that has never run, at tiny sizes, on the real data and code.
#  1 FourRoom "length" lower level (new config fourroom_lewm_seg1_rf): 20 training batches, kind check, flat planner on 2 tasks
#  2 frozen level 2 on a SEGMENTED level 1 (never run before): cache (20 episodes) + train_l3 30 steps (both and plain recipes), twins, hash check
#  3 frozen level 2 on the real AntMaze lewm_seg1_rf (10 episodes, residual recipe) and on Bursting's fourroom_lewm (10 episodes, plain recipe)
#  4 END-TO-END residual level 2 (never run before in the joint trainer at level 2): FourRoom (both, len) and (residual, resid), 20 batches
#    at the real batch size (peak GPU memory is printed: the 40 GB A100 limit for the e2e batch of 128)
#  5 hierarchical planner on 2 tasks for one twin of each new kind (frozen-on-len, e2e-len-both, e2e-resid-resid)
# All outputs are named grid_smoke_*. SMOKE_OK is written only if every step passes.
source ${GRID_COMMON:-/scratch/js16012/burst_grid/jobs/grid_common.sh} || exit 9
cd $R/h_jepa; SECONDS=0; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True GRID_COMMON=$JG/grid_common.sh
rm -f $KG/SMOKE_OK; fails=""; ok() { echo "SMOKE STEP $1: $([ $2 -eq 0 ] && echo PASS || echo FAIL)"; [ $2 -eq 0 ] || fails="$fails $1"; }
for d in fourroom ant; do rm -rf $H/ckpts/$d/grid_smoke_* $H/results/grid_smoke_*; done; rm -f $H/l3cache/grid_smoke_*
stage "smoke on $(cat /proc/sys/kernel/hostname 2>/dev/null)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
( m=0; while sleep 15; do u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1); [ -n "$u" ] && [ "$u" -gt "$m" ] && m=$u && echo $m > $KG/smoke_peak_mb; done ) & mon=$!
TINY="trainer.max_epochs=1 +trainer.limit_train_batches=20 +trainer.limit_val_batches=2"

stage "1 FourRoom length lower level (tiny)"; envrow fourroom; B=grid_smoke_fr_len; BO=$H/ckpts/fourroom/$B/seed42/${B}_object.ckpt
$P main_hjepa.py --config-name fourroom_lewm_seg1_rf output_model_name=$B seed=42 planning_eval.enabled=false final_probing_decoding_eval.enabled=false $TINY +level1.segmentation.max_episodes=40 2>&1 \
  | grep -v -i "warn\|deprecat" | tr '\r' '\n' | grep -E "segmented level 1|done in|rror|Trace|Killed|out of memory" | cut -c1-220
r=$?; [ -f $BO ] && r=0 || r=1; [ $r = 0 ] && { CUDA_VISIBLE_DEVICES= $P $JG/verify_grid.py none len $BO:bottom | grep -E "^(OK|FAIL)"; r=${PIPESTATUS[0]}; }
[ $r = 0 ] && { gl_pick; $P eval.py --config-name fourroom_flat policy=$BO seed=42 output.dir=$H/results/$B/fourroom_flat/p42 eval.num_eval=2 2>&1 | grep -E "success_rate|rror|Trace" | tail -2; r=${PIPESTATUS[0]}; }
echo "$(date) smoke" > $H/ckpts/fourroom/$B/seed42/DONE 2>/dev/null; ok 1 $r

stage "2 frozen level 2 on a segmented level 1 (FourRoom tiny length lower level)"; CP=$H/l3cache/grid_smoke_fr_len_l1; r=0
for sp in val train; do $P l3_cache.py --split $sp --pretrained $BO --config fourroom_lewm --level 1 --max_episodes 20 --out ${CP}_$sp.pt 2>&1 | grep -E "saved|rror|Trace" | cut -c1-220; [ -f ${CP}_$sp.pt ] || r=1; done
[ $r = 0 ] && { E=fourroom BOT=len ARMS_RUN="l2o_fact_uni_resid l2o_fixed2" CP_OVERRIDE=$CP LOWER_OVERRIDE=$BO NAME_PREFIX=grid_smoke_ TRAIN_EXTRA="--epochs 1 --steps_per_epoch 30" bash $JG/grid_body_train.sh 2>&1 | grep -E "CMD|rror|Trace|^OK|^FAIL|VERIFY|rc=" | cut -c1-300; r=${PIPESTATUS[0]}; }
ok 2 $r

stage "3a frozen level 2 on the real AntMaze lewm_seg1_rf (10 episodes, residual recipe)"; envrow ant; CPA=$H/l3cache/grid_smoke_ant_len_l1; r=0
lowerdone ant len || { echo "lewm_seg1_rf not installed (grid_install.sh)"; r=1; }
[ $r = 0 ] && for sp in val train; do $P l3_cache.py --split $sp --pretrained $(lowerobj ant len) --config ant_lewm --level 1 --max_episodes 10 --out ${CPA}_$sp.pt 2>&1 | grep -E "saved|rror|Trace" | cut -c1-220; [ -f ${CPA}_$sp.pt ] || r=1; done
[ $r = 0 ] && { E=ant BOT=len ARMS_RUN="l2o_fact_fixed2_resid" CP_OVERRIDE=$CPA NAME_PREFIX=grid_smoke_ TRAIN_EXTRA="--epochs 1 --steps_per_epoch 30" bash $JG/grid_body_train.sh 2>&1 | grep -E "CMD|rror|Trace|^OK|^FAIL|VERIFY|rc=" | cut -c1-300; r=${PIPESTATUS[0]}; }
ok 3a $r
stage "3b frozen level 2 on Bursting's fourroom_lewm (10 episodes, plain recipe)"; envrow fourroom; CPP=$H/l3cache/grid_smoke_fr_plain_l1; r=0
lowerdone fourroom plain || { echo "fourroom_lewm seed 42 missing or without DONE"; r=1; }
[ $r = 0 ] && for sp in val train; do $P l3_cache.py --split $sp --pretrained $(lowerobj fourroom plain) --config fourroom_lewm --level 1 --max_episodes 10 --out ${CPP}_$sp.pt 2>&1 | grep -E "saved|rror|Trace" | cut -c1-220; [ -f ${CPP}_$sp.pt ] || r=1; done
[ $r = 0 ] && { E=fourroom BOT=plain ARMS_RUN="l2o_fixed2" CP_OVERRIDE=$CPP NAME_PREFIX=grid_smoke_ TRAIN_EXTRA="--epochs 1 --steps_per_epoch 30" bash $JG/grid_body_train.sh 2>&1 | grep -E "CMD|rror|Trace|^OK|^FAIL|VERIFY|rc=" | cut -c1-300; r=${PIPESTATUS[0]}; }
ok 3b $r

stage "4 end-to-end residual level 2, FourRoom, 20 batches at the config batch size ${BATCH:-128}"
for cell in "l2o_fact_uni_resid len +level1.segmentation.max_episodes=40" "l2o_fact_fixed2_resid resid +level2.segmentation.max_episodes=40"; do
  set -- $cell; N=grid_smoke_$(xname fourroom $1 $2)
  E=fourroom ARM=$1 BOT=$2 NAME=$N OVERRIDES="$TINY $3" bash $JG/grid_body_e2e.sh 2>&1 | grep -E "CMD|segment|rror|Trace|Killed|out of memory|^OK|^FAIL|VERIFY|rc=" | cut -c1-300; ok "4-$1-$2" ${PIPESTATUS[0]}; done
echo "peak GPU memory so far: $(cat $KG/smoke_peak_mb 2>/dev/null) MiB (40 GB card = 40960 MiB; a full e2e run holds more than 20 batches)"

stage "5 hierarchical planner, 2 tasks, planner seed 42"
E=fourroom NAME=grid_smoke_fourroom_l2o_fact_uni_resid_ls BOT=len TOPK=uni_resid LOWER=$BO EVI=1 PSEEDS=42 EVAL_EXTRA="eval.num_eval=2" bash $JG/grid_body_eval.sh 2>&1 | grep -E "^OK|^FAIL|VERIFY|RESULT|rror|Trace|rc=" | cut -c1-300; ok 5a ${PIPESTATUS[0]}
E=fourroom NAME=grid_smoke_$(xname fourroom l2o_fact_uni_resid len) BOT=len TOPK=uni_resid EVI=1 PSEEDS=42 EVAL_EXTRA="eval.num_eval=2" bash $JG/grid_body_eval.sh 2>&1 | grep -E "^OK|^FAIL|VERIFY|RESULT|rror|Trace|rc=" | cut -c1-300; ok 5b ${PIPESTATUS[0]}
E=fourroom NAME=grid_smoke_$(xname fourroom l2o_fact_fixed2_resid resid) BOT=resid TOPK=fixed2_resid EVI=1 PSEEDS=42 EVAL_EXTRA="eval.num_eval=2" bash $JG/grid_body_eval.sh 2>&1 | grep -E "^OK|^FAIL|VERIFY|RESULT|rror|Trace|rc=" | cut -c1-300; ok 5c ${PIPESTATUS[0]}

kill $mon 2>/dev/null; echo; echo "peak GPU memory: $(cat $KG/smoke_peak_mb 2>/dev/null) MiB; elapsed ${SECONDS}s"
if [ -z "$fails" ]; then echo "$(date) all smoke steps passed; peak $(cat $KG/smoke_peak_mb 2>/dev/null) MiB" > $KG/SMOKE_OK; echo "SMOKE PASS"; exit 0
else echo "SMOKE FAIL:$fails"; exit 1; fi
