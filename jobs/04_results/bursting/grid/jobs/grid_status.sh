#!/bin/bash
# Dec 11 (grid kit). One screen per environment: every cell of the grid at training seed 42.  ssh NODE 'bash /scratch/js16012/burst_grid/jobs/grid_status.sh'
source /scratch/js16012/burst_grid/jobs/grid_common.sh
echo "smoke: $(cat $KG/SMOKE_OK 2>/dev/null || echo "not passed (grid_smoke)")"
for e in ${ENVS:-fourroom ant}; do envrow $e; hrow $e 42 >/dev/null; TAG=$(evalrow 1 | cut -d'|' -f2); echo; echo "## $e (normal goals, tag $TAG; planner seeds 42 43 44)"
  for bot in $BOTS; do echo "lower $bot = $(lowername $e $bot): $(lowerdone $e $bot && echo DONE || echo missing)$( [ $bot = len ] && [ $e = fourroom ] && echo " | flat $(results_s $(lowername $e len) $FLATCFG)") | cache $([ $bot = resid ] && c=$H/l3cache/${e}_rlb_s42_l1 || c=$(cachep $e $bot); [ -f ${c}_train.pt ] && echo yes || echo no)$([ $bot = resid ] && echo " (hier kit)")"; done
  printf "%-24s %-7s %-42s %s\n" top bottom "frozen" "end-to-end"
  for bot in $BOTS; do for arm in $ARMS; do
      fz=$(existing frozen $e $arm $bot) && fz="existing on Torch" || { FN=$(fname $e $arm $bot); fz="$FN: $([ -f $H/ckpts/$e/$FN/seed42/DONE ] && echo "trained $(results_s ${FN}_fd2 $TAG)" || ([ -f $H/ckpts/$e/$FN/seed42/resume.pt ] && echo training || echo "-"))"; }
      xz=$(existing e2e $e $arm $bot) && xz="existing on Torch" || { N=$(xname $e $arm $bot); xz="$([ -f $H/ckpts/$e/$N/seed42/DONE ] && echo "trained $(results_s ${N}_fd2 $TAG)" || ([ -d $H/ckpts/$e/$N/seed42/lightning_resume ] && echo "training ($(ls $H/ckpts/$e/$N/seed42/*_epoch_*_object.ckpt 2>/dev/null | wc -l) epochs)" || echo "-"))"; }
      printf "%-24s %-7s %-42s %s\n" ${arm#l2o_} $bot "$(echo $fz | cut -c1-42)" "$xz"; done; done
  grep -h "^FAIL" $H/ckpts/$e/grid_${e}_*VERIFY.txt 2>/dev/null | cut -c1-200
done
echo "== errors"; grep -l -E "Traceback|GPU_FAIL|out of memory|Killed|BLOCKED|^FAIL " $L/g[sbctxe]_*.out 2>/dev/null | tail -8
if command -v squeue >/dev/null 2>&1; then echo "== queue"; squeue -u $USER -o "%.9i %.40j %.3t %.10M %R" | grep -E " g[sbctxe]_|JOBID"
  for A in $ACV $ADL; do sacct -u $USER -A $A -S 2026-09-01 -X -n -P -o ElapsedRaw,AllocTRES | awk -F"|" -v a=$A '{g=0; if (match($2,/gres\/gpu=[0-9]+/)) g=substr($2,RSTART+9,RLENGTH-9); s+=$1*g} END{printf "%s: %.1f GPU-hours used of 300\n", a, s/3600}'; done; fi
