#!/bin/bash
# Dec 17 cap watcher (limit: at most 2 of my GPU jobs running). One squeue call per 30 s, fixed job IDs, self-exiting.
# Holds each pending job as soon as its dependency clears (Torch refuses holds on dependency-pending jobs); releases in priority order while < 2 run.
ALL=26897946,26897911,26897909,26908400,26908401,26910084; PRI="26908401 26910084"; L=/scratch/js16012/tmp/bypass/droid16/cap2.log; declare -A REL
while :; do q=$(squeue -h -j $ALL -o "%i %T %r" 2>/dev/null); nrun=$(echo "$q" | grep -c " RUNNING "); left=0
  for p in $PRI; do l=$(echo "$q" | grep "^$p "); [ -z "$l" ] && continue; set -- $l
    [ "$2" = PENDING ] || continue; left=$((left + 1))
    if [ -n "${REL[$p]}" ]; then nrun=$((nrun + 1)); continue; fi                       # released, not started yet: counts as a slot
    case "$3" in Dependency) ;; JobHeldUser) ;; *) scontrol hold $p && echo "$(date +%T) held $p (was $3)" >> $L;; esac; done
  for p in $PRI; do l=$(echo "$q" | grep "^$p "); [ -z "$l" ] && continue; set -- $l
    if [ "$2" = PENDING ] && [ "$3" = JobHeldUser ] && [ -z "${REL[$p]}" ] && [ $nrun -lt 2 ]; then scontrol release $p && { REL[$p]=1; nrun=$((nrun + 1)); echo "$(date +%T) released $p" >> $L; }; fi; done
  [ $left -eq 0 ] && { echo "$(date +%T) nothing pending: exit" >> $L; exit 0; }; sleep 30; done
