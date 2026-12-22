# Dec 13 llqrl study: unit table. urow NAME -> ENVDIR FULL L1TR L1VA FULLOBJ TWINOBJ ZTR ZVA HP (head path)
H=/scratch/js16012/hjepa_home; P=/scratch/js16012/envs/hjepa/bin/python; CODE=/scratch/js16012/baselines/distance_snap_dec13/burst_dist/code
UNITS_ALL="l2o_rand_uni l2o_rand_uni_ts43 l2o_rand_uni_ts44 fourroom_l2o_rand_uni pusht_l2o_fixed2 cube_l2o_fixed2"
urow() {
  FULL=$1
  case $FULL in
    l2o_*) ENVDIR=ant; L1TR=$H/l3cache/l1_train.pt; L1VA=$H/l3cache/l1_val.pt;;
    fourroom_*) ENVDIR=fourroom; L1TR=$H/l3cache/fourroom_l1_train.pt; L1VA=$H/l3cache/fourroom_l1_val.pt;;
    pusht_*) ENVDIR=pusht; L1TR=$H/l3cache/pusht_l1_train.pt; L1VA=$H/l3cache/pusht_l1_val.pt;;
    cube_*) ENVDIR=cube; L1TR=$H/l3cache/cube_l1_train.pt; L1VA=$H/l3cache/cube_l1_val.pt;;
    *) echo "unknown unit $FULL"; return 1;;
  esac
  TWIN=${FULL}_fd2; FULLOBJ=$H/ckpts/$ENVDIR/$FULL/seed42/${FULL}_object.ckpt; TWINOBJ=$H/ckpts/$ENVDIR/$TWIN/seed42/${TWIN}_object.ckpt
  local s=${SMOKE:+_smoke}; ZTR=$H/l3cache/llqrl_${FULL}_l2z${s}_train.pt; ZVA=$H/l3cache/llqrl_${FULL}_l2z${s}_val.pt
  HP=$H/distheads_llqrl${s}/$FULL/qrl/head.pt
}
