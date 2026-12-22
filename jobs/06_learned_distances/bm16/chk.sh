#!/bin/bash
# compact checkpoint: running jobs, pending count, failures since start, incomplete cells
cd /scratch/js16012/tmp/bypass/bm16
echo "== $(date) running:"; squeue -u js16012 -h -t R -o "%.10i %.26j %.9M %N" | grep bm16
echo "pending bm16: $(squeue -u js16012 -h -t PD -o %j | grep -c bm16)  SMOKE_OK: $(ls scene_long/SMOKE_OK 2>/dev/null)"
echo "== non-completed finished jobs:"; sacct -u js16012 -S 2026-12-16T18:00 -X --format=JobID,JobName%28,State%22,Elapsed,ExitCode -P | grep bm16 | grep -v "COMPLETED\|RUNNING\|PENDING" | tail -25
echo "== cells: done $(python3 fill_table.py | grep -c '^| .*| [0-9]') incomplete $(python3 fill_table.py | grep -c INCOMPLETE)"
python3 fill_table.py | grep INCOMPLETE | grep -v "\[0/0 tasks\] \[0/0 tasks\] \[0/0 tasks\]" | cut -c1-170
