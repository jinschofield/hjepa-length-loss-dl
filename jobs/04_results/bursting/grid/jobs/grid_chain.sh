#!/bin/bash
# Dec 11 (grid kit). Run ON THE NODE:   ssh NODE 'DRY=1 bash /scratch/js16012/burst_grid/jobs/grid_chain.sh'    (DRY=1 prints, submits nothing)
# Top x bottom x {frozen, e2e} grid at training seed 42, FourRoom and AntMaze. Safe to re-run: skips cells that exist on Torch, finished
# work, and work in the queue; cancels its OWN pending jobs (names g?_*) that can never start (DependencyNeverSatisfied); lists recent
# NODE_FAIL/FAILED/TIMEOUT of its jobs (their work is unfinished, so a re-run resubmits it and training resumes from its checkpoint).
# Order: 1 smoke (grid_smoke, DL, about 1 GPU-hour) -> nothing else is submitted until $KG/SMOKE_OK exists (NOSMOKE=1 overrides);
#        2 length lower level (FourRoom fourroom_lewm_seg1_rf; AntMaze lewm_seg1_rf is shipped from Torch);
#        3 frozen cells: per (env, bottom) one cache job, one training job per account (arms of that account packed on one GPU),
#          one evaluation job per (arm, evaluation) (planner seeds 42 43 44 packed);
#        4 end-to-end cells: one training job per cell, then its evaluation job(s).
# Accounts (the user's rule): any length option -> DL (ds_ga_1008_002-2026fa); else residual -> CV (csci_ga_2271-2026fa); plain/plain -> DL.
# The frozen residual-bottom row is the hier kit's wave 2/3 (<env>_rlb_<arm>): reported here, never submitted here.
# Switches: ENVS (default "fourroom ant"), PARTS (default "bottom frozen e2e"), BOTTOMS (frozen; default "plain len"), XBOTTOMS (e2e;
#   default "plain resid len"), TOPS (default all four arms), XENVS (envs with e2e cells; default "fourroom": AntMaze e2e costs about
#   45 GPU-h per cell, give XENVS="fourroom ant" to include it), FAR=1 (also far-goal evaluations), ONLY_ACCT=cv|dl (submit only that
#   account's jobs), E2E_CELLS (default "rand_uni:plain" = the one e2e cell; "all" = every e2e cell), BATCH (e2e batch size; default the config's 128), NOSMOKE=1, MAXSUB (stop after this many submissions; default 40).
source /scratch/js16012/burst_grid/jobs/grid_common.sh; nsub=0; MAXSUB=${MAXSUB:-40}
ENVS=${ENVS:-fourroom ant}; PARTS=${PARTS:-bottom frozen e2e}; BOTTOMS=${BOTTOMS:-plain len}; XBOTTOMS=${XBOTTOMS:-plain resid len}
TOPS=${TOPS:-$ARMS}; XENVS=${XENVS:-fourroom}
E2E_CELLS=${E2E_CELLS:-rand_uni:plain}   # Dec 11 user decision: ONE end-to-end cell (FourRoom, length top, plain bottom) against its frozen twin
                                          # fourroom_l2o_rand_uni_lw. Space-separated <arm without l2o_>:<bottom>; E2E_CELLS=all = the whole e2e grid.
declare -A NS; declare -A JOB                                      # job name -> id (queued before this run, or submitted by it; "dry" in a dry run)
sb() {   # sb ACCOUNT NAME sbatch-args... : submits (or, DRY=1, pretends) and sets J; never inside $( ) so the counters survive
  local a=$1 n=$2; shift 2; J=""
  if [ -n "${ONLY_ACCT:-}" ] && [ "$(ashort $a)" != "$ONLY_ACCT" ]; then J="(skipped: ONLY_ACCT=$ONLY_ACCT)"; return; fi
  if [ $nsub -ge $MAXSUB ]; then J="(not submitted: MAXSUB=$MAXSUB reached)"; return; fi
  if [ -n "${DRY:-}" ]; then J=dry; nsub=$((nsub+1)); NS[$(ashort $a)]=$(( ${NS[$(ashort $a)]:-0} + 1 )); echo "   would run: sbatch -A $a --job-name=$n $*" | cut -c1-400
  else J=$(sbatch --parsable -A $a --job-name=$n "$@"); [ -n "$J" ] && { nsub=$((nsub+1)); NS[$(ashort $a)]=$(( ${NS[$(ashort $a)]:-0} + 1 )); }; fi
  JOB[$n]=$J; }
isid() { [[ "$1" =~ ^[0-9]+$ ]]; }
echo "grid chain $(date '+%F %T')${DRY:+   DRY RUN}   envs: $ENVS   parts: $PARTS   frozen bottoms: $BOTTOMS   e2e envs: $XENVS   evaluations: $(evis)"
for a in $ACV $ADL; do echo "probe $a: $(sbatch --test-only -A $a --partition=c12m85-a100-1 --gres=gpu:1 --wrap=true 2>&1 | head -1 | cut -c1-110)"; done
SQ=$(squeue -h -u $USER -o "%i|%j|%T|%r" 2>/dev/null)
echo "$SQ" | awk -F'|' '$2 ~ /^g[sbctxe]_/ && $3=="PENDING" && $4 ~ /DependencyNeverSatisfied/ {print $1" "$2}' | while read id nm; do
  if [ -n "${DRY:-}" ]; then echo "would cancel $id $nm (DependencyNeverSatisfied)"; else scancel $id && echo "cancelled $id $nm (DependencyNeverSatisfied)"; fi; done
[ -n "${DRY:-}" ] || SQ=$(squeue -h -u $USER -o "%i|%j|%T|%r" 2>/dev/null)
sacct -u $USER -S $(date -d '-4 days' +%F) -X -n -P -o JobID,JobName,State 2>/dev/null | awk -F'|' '$2 ~ /^g[sbctxe]_/ && $3 ~ /NODE_FAIL|FAILED|TIMEOUT|OUT_OF_ME/ {print "earlier: "$1" "$2" "$3}' | tail -12
qid() { [ -n "${JOB[$1]:-}" ] && { echo "${JOB[$1]}"; return; }; echo "$SQ" | awk -F'|' -v n="$1" '$2==n {print $1; exit}'; }
dep_on() { isid "$1" && echo "--dependency=afterok:$1"; [ "$1" = dry ] && echo "--dependency=afterok:<the-job-above>"; return 0; }
has() { isid "$1" || [ "$1" = dry ]; }        # a job that exists (queued, submitted now, or pretended in a dry run)

# 1. smoke gate
if [ -z "${NOSMOKE:-}" ] && [ ! -f $KG/SMOKE_OK ]; then
  j=$(qid gs_smoke); if [ -n "$j" ]; then echo "gs_smoke: in the queue ($j); nothing else is submitted until it writes $KG/SMOKE_OK"
  else sb $ADL gs_smoke $JG/grid_smoke.sbatch; echo "gs_smoke (every new code path, tiny sizes, about 1 GPU-hour, DL): $J"; echo "nothing else is submitted until the smoke test passes; re-run this chain after it ends (NOSMOKE=1 DRY=1 previews the rest)"; fi
  echo; echo "submitted: $nsub job(s)${DRY:+ (dry run: none really)}"; exit 0
fi
[ -f $KG/SMOKE_OK ] && echo "smoke: $(cat $KG/SMOKE_OK)"

for e in $ENVS; do envrow $e || continue; hrow $e 42 >/dev/null; echo; echo "############ $e"
  # 2. length lower level (AntMaze: Torch's lewm_seg1_rf, installed by grid_install.sh; FourRoom: trained here)
  if echo " $PARTS " | grep -q " bottom "; then
    if lowerdone $e len; then echo "length lower level $(lowername $e len): DONE$( [ $e = fourroom ] && echo ", flat planner $(results_s $(lowername $e len) $FLATCFG)")"
    elif [ $e = ant ]; then echo "AntMaze length lower level lewm_seg1_rf: BLOCKED, not installed (run grid_install.sh)"
    elif [ -n "$(qid gb_$e)" ]; then echo "gb_$e: in the queue ($(qid gb_$e))"
    else sb $ADL gb_$e --export=ALL,E=$e${BATCH:+,BATCH=$BATCH} $JG/grid_bottom.sbatch; echo "length lower level $(lowername $e len) (10 epochs + flat planner, dl): $J"; fi
  fi
  # 3. frozen cells
  if echo " $PARTS " | grep -q " frozen "; then
    for arm in $TOPS; do r=$(fname $e $arm resid); echo "frozen resid-bottom $arm = hier kit wave 2/3 ($r): $([ -f $H/ckpts/$e/$r/seed42/DONE ] && echo "trained; normal goals: $(results_s ${r}_fd2 $(evalrow 1 | cut -d'|' -f2))" || echo "not trained yet (hier_chain WAVE=2)")"; done
    for bot in $BOTTOMS; do [ $bot = resid ] && continue; echo "## frozen, bottom $bot ($(lowername $e $bot))"
      ldep=""
      if ! lowerdone $e $bot; then bj=$(qid gb_$e)
        if [ $bot = len ] && has "$bj"; then ldep=$(dep_on $bj); echo "lower level: training (gb_$e $bj)"
        else echo "bottom $bot: BLOCKED, $(lowerobj $e $bot) missing or without DONE"; continue; fi; fi
      CP=$(cachep $e $bot); cj=$(qid gc_${e}_$bot)
      if [ -f ${CP}_train.pt ] && [ -f ${CP}_val.pt ]; then echo "cache: present"
      elif [ -n "$cj" ]; then echo "gc_${e}_$bot: in the queue ($cj)"
      else sb $ADL gc_${e}_$bot $ldep --export=ALL,E=$e,BOT=$bot $JG/grid_cache.sbatch; cj=$J; echo "cache gc_${e}_$bot (dl): $J"; fi
      for A in $ACV $ADL; do need=""; n=gt_${e}_${bot}_$(ashort $A)
        for arm in $TOPS; do [ "$(acct_of $arm $bot)" = "$A" ] || continue; x=$(existing frozen $e $arm $bot) && { echo "$arm: EXISTING $x"; continue; }
          FN=$(fname $e $arm $bot); [ -f $H/ckpts/$e/$FN/seed42/DONE ] && [ -f $H/ckpts/$e/${FN}_fd2/seed42/${FN}_fd2_object.ckpt ] && { echo "$FN: trained"; continue; }; need="$need $arm"; done
        [ -z "$need" ] && continue; [ -n "$(qid $n)" ] && { echo "$n: in the queue ($(qid $n))"; continue; }
        sb $A $n $(dep_on $cj) --export=ALL,E=$e,BOT=$bot,ARMS_RUN="$(echo $need)" $JG/grid_train.sbatch; echo "train$need on one GPU ($(ashort $A)): $J"; done
      for arm in $TOPS; do existing frozen $e $arm $bot >/dev/null && continue; A=$(acct_of $arm $bot); FN=$(fname $e $arm $bot); T=${FN}_fd2; tj=$(qid gt_${e}_${bot}_$(ashort $A))
        for k in $(evis); do IFS='|' read -r EVC TAG TF OV <<< "$(evalrow $k)"; n=ge_${e}_${arm#l2o_}_${bot}_f_$TAG
          [ "$(results_n $T $TAG)" = 3 ] && { echo "$T $TAG: done $(results_s $T $TAG)"; continue; }
          [ -n "$(qid $n)" ] && { echo "$n: in the queue"; continue; }
          if [ -f $H/ckpts/$e/$T/seed42/${T}_object.ckpt ]; then d=""; elif has "$tj"; then d=$(dep_on $tj); else echo "$T $TAG: waits for its training"; continue; fi
          sb $A $n $d --export=ALL,E=$e,NAME=$FN,BOT=$bot,TOPK=$(topkind $arm),LOWER=$(lowerobj $e $bot),EVI=$k $JG/grid_eval.sbatch; echo "evaluate $T $TAG ($(ashort $A)): $J"; done; done
    done
  fi
  # 4. end-to-end cells
  if echo " $PARTS " | grep -q " e2e " && echo " $XENVS " | grep -q " $e "; then echo "## end-to-end ($e)"
    for bot in $XBOTTOMS; do for arm in $TOPS; do A=$(acct_of $arm $bot); N=$(xname $e $arm $bot); T=${N}_fd2; n=gx_${e}_${arm#l2o_}_$bot
      [ "$E2E_CELLS" = all ] || echo " $E2E_CELLS " | grep -q " ${arm#l2o_}:$bot " || continue
      x=$(existing e2e $e $arm $bot) && { echo "e2e $arm / bottom $bot: EXISTING $x"; continue; }
      xj=$(qid $n)
      if [ -f $H/ckpts/$e/$T/seed42/${T}_object.ckpt ]; then echo "$N: trained"
      elif [ -n "$xj" ]; then echo "$n: in the queue ($xj)"
      else sb $A $n --export=ALL,E=$e,ARM=$arm,BOT=$bot${BATCH:+,BATCH=$BATCH} $JG/grid_e2e.sbatch; xj=$J; echo "e2e $N ($(ashort $A)): $(xconfig $e $arm $bot) + [$(xoverrides $e $arm $bot)]: $J"; fi
      for k in $(evis); do IFS='|' read -r EVC TAG TF OV <<< "$(evalrow $k)"; n=ge_${e}_${arm#l2o_}_${bot}_x_$TAG
        [ "$(results_n $T $TAG)" = 3 ] && { echo "$T $TAG: done $(results_s $T $TAG)"; continue; }
        [ -n "$(qid $n)" ] && { echo "$n: in the queue"; continue; }
        if [ -f $H/ckpts/$e/$T/seed42/${T}_object.ckpt ]; then d=""; elif has "$xj"; then d=$(dep_on $xj); else echo "$T $TAG: waits for its training"; continue; fi
        sb $A $n $d --export=ALL,E=$e,NAME=$N,BOT=$bot,TOPK=$(topkind $arm),LOWER=none,EVI=$k $JG/grid_eval.sbatch; echo "evaluate $T $TAG ($(ashort $A)): $J"; done
    done; done
  fi
done
echo; echo "submitted: $nsub job(s)${DRY:+ (dry run: none really)}"
echo "by account: CV ${NS[cv]:-0}, DL ${NS[dl]:-0}"; squeue -u $USER -o "%.9i %.40j %.3t %.10M %R" 2>/dev/null | grep -E " g[sbctxe]_|JOBID"
