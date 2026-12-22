#!/bin/bash
# launch_joint.sh ENVDIR NAME CONFIG "OVERRIDES" NCHUNKS EVALCFG HELD   -- chains resumable training chunks, then (background) waits for DONE,
# builds the held-length twin (HELD=2) and submits 3 planner-seed evals on EVALCFG.  ENVDIR = ant | pusht.
E=$1; NAME=$2; CONFIG=$3; OV=$4; N=$5; EVALCFG=$6; HELD=$7; SEED=42
cd /scratch/js16012/H-JEPA_official; LOG=/scratch/js16012/tmp/antmaze_jobs.txt; H=/scratch/js16012/hjepa_home
echo "== joint $E/$NAME ($CONFIG; $OV) $(date)" >> $LOG
DEP=""; for i in $(seq 1 $N); do J=$(sbatch --parsable --partition=${PART:-h200_cds,h200_public,a100_cds,l40s_public} $DEP --job-name=${NAME} --export=ALL,ENVDIR=$E,CONFIG=$CONFIG,NAME=$NAME,SEED=$SEED,OVERRIDES="$OV" scripts/slurm_nyu/hjepa_train.sbatch); echo "$NAME chunk $i job $J" >> $LOG; DEP="--dependency=afterany:$J"; done
nohup bash -c "
until [ -f $H/ckpts/$E/$NAME/seed$SEED/DONE ]; do sleep 300; done
export HJEPA_HOME=$H HJEPA_CKPT_ENV=$E; cd /scratch/js16012/H-JEPA_official
/scratch/js16012/envs/hjepa/bin/python h_jepa/make_forced_dur.py $NAME ${NAME}_fd$HELD $HELD
for PS in 42 43 44; do J=\$(sbatch --parsable --partition=a100_cds,l40s_public --job-name=ev_${NAME}_fd${HELD}_${EVALCFG}_p\$PS --export=ALL,POLICY=$H/ckpts/$E/${NAME}_fd$HELD/seed$SEED/${NAME}_fd${HELD}_object.ckpt,EVALCFG=$EVALCFG,OUTDIR=$H/results/${NAME}_fd$HELD/$EVALCFG/p\$PS,SEED=\$PS scripts/slurm_nyu/hjepa_eval.sbatch); echo \"eval ${NAME}_fd$HELD $EVALCFG planner \$PS job \$J\" >> $LOG; done
echo \"post $NAME done \$(date)\" >> $LOG" > /scratch/js16012/tmp/post_joint_$NAME.log 2>&1 &
echo "$NAME: $N chunks chained, post step armed"
