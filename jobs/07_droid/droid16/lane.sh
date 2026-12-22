#!/bin/bash
# lane.sh <lane 1-4> <sbatch args...>: submit on torch_pr_1492_general / l40s_public, chained afterany behind the lane's last job, so at most 4 jobs run at once.
D=/scratch/js16012/tmp/bypass/droid16; L=$1; shift; f=$D/lanes/$L; dep=""
if [ -f $f ]; then last=$(tail -1 $f | awk '{print $1}'); squeue -h -j $last -o %i 2>/dev/null | grep -q . && dep="--dependency=afterany:$last"; fi
J=$(sbatch --parsable --account=torch_pr_1492_general --partition=l40s_public --requeue $dep "$@") || exit 1
echo "$J $(date +%F_%T) $dep $*" >> $f; echo "$J $(date +%F_%T) lane $L $dep $*" >> $D/jobs.txt; echo $J
