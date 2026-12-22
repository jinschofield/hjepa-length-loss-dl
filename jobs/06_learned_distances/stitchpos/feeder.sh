#!/bin/bash
# Dec 17 (v4, order of 07:20): at most CAP jobs of this experiment queued or running; refreshes FULL_matrix.md.
# Each queue entry has a group (grp); lower = first. An entry is submitted when its own needs exist (an evaluation: its own head.pt). If the cap is
# full and one of our PENDING jobs has a higher group number, that pending job is cancelled (re-queued later, no try counted). Running jobs and
# other agents' jobs are never touched. Stop: touch state/STOP. State: state/jobs.tsv, state/tries_<name>.
D=/scratch/js16012/tmp/bypass/stitchpos; cd $D; CAP=${CAP:-3}; mkdir -p state
grp() { case $1 in
  sp_ev_antd5_F|sp_ev_antn_F) echo 0;;
  sp_tr_cube|sp_ev_cube_F|sp_ev_cube_c|sp_ev_frfar_F42|sp_ev_frfar_F43|sp_droid_F|sp_droid_F43) echo 1;;
  sp_ev_frfar_F44|sp_droid_F44) echo 2;;
  sp_ev_sc20_F|sp_ev_sc20_c) echo 2;;
  sp_droid_F*) echo 3;;
  sp_tr_sf|sp_ev_frfar_*) echo 4;;
  sp_ev_sc80_F|sp_ev_sc80_c) echo 5;;
  sp_ev_ant*podexp|sp_ev_ant*_L) echo 6;;
  sp_ev_*_R*) echo 9;;
  *) echo 7;; esac; }
# Dec 17 08:35: both public partitions, and time limits = measured duration + 30 % (backfill favours short jobs). Evaluations skip finished seeds on a retry.
# Dec 17 13:50: split across two accounts. state/acct_<name> containing "cds" routes that entry to the research account and its partitions.
acct() { case $1 in sp_ev_*_F|sp_ev_*_F4?|sp_droid_F*) echo "--account=torch_pr_236_cds --partition=h200_cds,h200_public,a100_cds,l40s_public";; *) echo "--account=torch_pr_1492_general --partition=l40s_public,h200_public";; esac; }   # Dec 17 15:10: only FULL rows and DROID use the research account (group GPU limit shared with the lab); at most CDSCAP of our jobs there
tlim() { case $1 in
  sp_tr_cube|sp_tr_sf) echo 01:30:00;; sp_tr_pp) echo 01:00:00;; sp_droid_F*) echo 01:45:00;;
  sp_ev_antn_*) echo 01:35:00;; sp_ev_antd5_*|sp_ev_antc6_*|sp_ev_antd7_*) echo 03:55:00;;
  sp_ev_pusht_*) echo 00:40:00;; sp_ev_sc20_*) echo 01:00:00;; sp_ev_sc*|sp_ev_cube_*) echo 01:30:00;; sp_ev_fr*) echo 02:30:00;;
  *) echo 04:00:00;; esac; }
while [ ! -f state/STOP ]; do
  sqa=$(squeue -u js16012 -h -o "%j %t %i" 2>/dev/null) || { sleep 120; continue; }
  mine=$(echo "$sqa" | grep -E "^sp_(tr|ev|train|eval|multi|t1|droid_F)"); n=$(echo "$mine" | grep -c .); left=0
  awk -F'|' 'NF>=5' queue.txt | while IFS='|' read -r name rest; do echo "$(grp $name)|$name|$rest"; done | sort -s -t'|' -k1,1n > state/order.tmp
  while IFS='|' read -r c name needs dones envs script; do [ -z "$name" ] && continue
    [ $c = 9 ] && [ ! -f state/R_OK ] && continue
    ok=1; for f in $dones; do [ -f $f ] || ok=0; done; [ $ok = 1 ] && continue; left=$((left + 1))
    echo "$mine" | grep -q "^$name " && continue
    ok=1; for f in $needs; do [ -f $f ] || ok=0; done; [ $ok = 1 ] || continue
    t=$(cat state/tries_$name 2>/dev/null || echo 0); [ $t -ge 3 ] && continue
    if acct $name | grep -q 236_cds; then nc=$(squeue -u js16012 -A torch_pr_236_cds -h -o %j 2>/dev/null | grep -c "^sp_"); [ $nc -ge ${CDSCAP:-4} ] && continue; fi
    if [ $n -ge $CAP ]; then v=""; vg=$c
      while read -r pn pt pj; do [ "$pt" = PD ] || continue; g=$(grp $pn); [ $g -gt $vg ] && { v="$pn $pj"; vg=$g; }; done <<< "$mine"
      [ -z "$v" ] && continue
      scancel ${v#* }; echo "$(date +%H:%M) cancelled pending ${v% *} (${v#* }) for $name" >> state/feeder.log; mine=$(echo "$mine" | grep -v " ${v#* }$"); n=$((n - 1)); fi
    j=$(eval "env $envs sbatch --parsable --export=ALL $(acct $name) --nice=$((c * 20)) $(case $name in sp_droid_F*) echo --mem=64G;; sp_ev_fr*) echo --mem=32G;; esac) --time=$(tlim $name) --job-name=$name $script" 2>&1); echo $((t + 1)) > state/tries_$name
    printf "%s\t%s\t%s\n" "$name" "$j" "$(date +%m-%d_%H:%M)" >> state/jobs.tsv; n=$((n + 1)); mine="$mine
$name PD $j"; sleep 2
  done < state/order.tmp
  python3 full_matrix.py > state/matrix.log 2>&1
  [ $left = 0 ] && { echo "queue finished $(date)"; break; }
  sleep 180
done
