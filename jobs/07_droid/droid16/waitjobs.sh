#!/bin/bash
# waitjobs.sh id,id,... : return when none of the jobs is in the queue; then print their sacct lines.
while squeue -h -j $1 -o %i 2>/dev/null | grep -q .; do sleep 60; done; sacct -j $1 -X -n -o jobid,jobname%44,state,elapsed,nodelist
