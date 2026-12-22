#!/bin/bash
# post_joint.sh ENVDIR NAME EVALCFG HELD : the waiter launch_joint.sh arms inline, as a file so it can be re-armed after a login-node crash.
E=$1; NAME=$2; EVALCFG=$3; HELD=$4; SEED=42; H=/scratch/js16012/hjepa_home; LOG=/scratch/js16012/tmp/antmaze_jobs.txt
until [ -f $H/ckpts/$E/$NAME/seed$SEED/DONE ]; do sleep 300; done
export HJEPA_HOME=$H HJEPA_CKPT_ENV=$E; cd /scratch/js16012/H-JEPA_official
[ -f $H/ckpts/$E/${NAME}_fd$HELD/seed$SEED/${NAME}_fd${HELD}_object.ckpt ] || /scratch/js16012/envs/hjepa/bin/python h_jepa/make_forced_dur.py $NAME ${NAME}_fd$HELD $HELD
for PS in 42 43 44; do [ -f $H/results/${NAME}_fd$HELD/$EVALCFG/p$PS/metrics.yaml ] && continue; squeue -u js16012 -h -n ev_${NAME}_fd${HELD}_${EVALCFG}_p$PS | grep -q . && continue; J=$(sbatch --parsable --partition=a100_cds,l40s_public,h200_cds,h200_public --job-name=ev_${NAME}_fd${HELD}_${EVALCFG}_p$PS --export=ALL,POLICY=$H/ckpts/$E/${NAME}_fd$HELD/seed$SEED/${NAME}_fd${HELD}_object.ckpt,EVALCFG=$EVALCFG,OUTDIR=$H/results/${NAME}_fd$HELD/$EVALCFG/p$PS,SEED=$PS scripts/slurm_nyu/hjepa_eval.sbatch); echo "eval ${NAME}_fd$HELD $EVALCFG planner $PS job $J" >> $LOG; done
echo "post $NAME done $(date)" >> $LOG
