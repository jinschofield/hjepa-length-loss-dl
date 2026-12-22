#!/bin/bash
# Waits until one of the training jobs runs past the bad-node check (log has "node "), cancels the other pending ones. Prints the winner.
L=/scratch/js16012/H-JEPA_official/logs
while true; do
  for j in $(squeue -u js16012 -h -n pod_train -o %i); do
    f=$L/pod_train_$j.out
    if [ -f $f ] && grep -q "^node " $f; then
      for o in $(squeue -u js16012 -h -n pod_train -o %i); do [ $o != $j ] && scancel $o && echo "cancelled $o"; done
      echo "WINNER $j $(head -2 $f | tr '\n' ' ')"; exit 0
    fi
  done
  [ -z "$(squeue -u js16012 -h -n pod_train -o %i)" ] && { echo "NO pod_train jobs left"; exit 1; }
  sleep 30
done
