# Dec 16 droid16: shared paths. Pre-registration: /scratch/js16012/tmp/bypass/droid_strengthen_prediction_dec16.md
export PYTHONUNBUFFERED=1 TMPDIR=/scratch/js16012/tmp HJEPA_HOME=/scratch/js16012/hjepa_home HJEPA_CODE=/scratch/js16012/H-JEPA_official/h_jepa
D=/scratch/js16012/tmp/bypass/droid16; H=$HJEPA_HOME; R=/scratch/js16012/H-JEPA_official; P=/scratch/js16012/envs/hjepa/bin/python
DD=/scratch/js16012/baselines/distance_droid; BC=/scratch/js16012/baselines/distance/build_cache.py
FLT='grep --line-buffered -E "^(DATA|VAL|VALX|DONE|HEAD)|time cap|NONFINITE|rror|Trace|Killed"'
obj(){ echo $H/ckpts/droid/$1/seed42/$1_object.ckpt; }          # model name -> object checkpoint
gpumon(){ ( while sleep 600; do nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader 2>/dev/null | sed "s/^/[gpu] /"; done ) >&2 & MON=$!; }   # sets MON; never call inside $(...): the loop holds the pipe open and the job hangs
