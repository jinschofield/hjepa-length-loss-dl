#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=cs
#SBATCH --job-name=pod_feeder
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=47:00:00
#SBATCH --output=/scratch/js16012/tmp/bypass/podist/pod_feeder_%j.out
# Dec 13: (1) wait for the 5 heads (pod_train, any job id), cancel nothing; (2) submit the 9 evals once (submit_evals.sh); (3) wait until no
# pe_* job is left; (4) write the table (podist_table.py -> podist_table.txt, podist_dec13.json). Exits if training dies without heads.
D=/scratch/js16012/tmp/bypass/podist; H=/scratch/js16012/hjepa_home; cd $D
heads() { for u in ant/s42/podreg ant/s42/podsig ant/s42/qrl fourroom/s42/podreg fourroom/s42/podsig; do [ -f $H/distheads/$u/head.pt ] || return 1; done; }
echo "start $(date)"
twin() {  # once one pod_train job is past the bad-node check (log has "node "), cancel the other pod_train jobs (twins on other partitions)
  local L=/scratch/js16012/H-JEPA_official/logs j o
  for j in $(squeue -u js16012 -h -n pod_train -t R -o %i 2>/dev/null); do
    if grep -q "^node " $L/pod_train_$j.out 2>/dev/null; then
      for o in $(squeue -u js16012 -h -n pod_train -o %i); do [ $o != $j ] && scancel $o && echo "cancelled twin $o (winner $j) $(date)"; done; return; fi; done; }
until heads; do twin
  if [ -z "$(squeue -u js16012 -h -n pod_train -o %i 2>/dev/null)" ] && ! heads; then sleep 120; heads && break; echo "no pod_train job and heads missing: stop $(date)"; ls $H/distheads/*/s42/*/ 2>&1; exit 3; fi
  sleep 120; done
echo "heads present $(date)"; for f in $H/distheads/*/s42/*/head.pt.json; do echo "$f"; done
[ -f evals_submitted ] || { bash submit_evals.sh && touch evals_submitted; }
sleep 120; while [ -n "$(squeue -u js16012 -h -o %j 2>/dev/null | grep '^pe_')" ]; do sleep 300; done
echo "evals finished $(date)"; python3 podist_table.py > podist_table.txt 2>&1; cat podist_table.txt; echo "done $(date)"
