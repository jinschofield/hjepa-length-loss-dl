#!/bin/bash
# Dec 11 (grid kit). Run once on Bursting after unpacking (copies and checksums only; never overwrites an existing file):
#   bash /scratch/js16012/burst_grid/jobs/grid_install.sh
# 1. The four new configs -> $R/h_jepa/config/train (fourroom_lewm_seg1, fourroom_lewm_seg1_rf, ant_hjepa_l2_seg_l1rf, fourroom_hjepa_l2_seg_l1rf).
# 2. Torch's AntMaze lower levels for the grid -> $H/ckpts/ant: ant_lewm (plain bottom; Torch has no DONE for it, one is written here)
#    and lewm_seg1_rf (length bottom, 7 epochs, Oct 26), checked against Torch's md5.
source /scratch/js16012/burst_grid/jobs/grid_common.sh
for f in $KG/configs/*.yaml; do d=$R/h_jepa/config/train/$(basename $f)
  if [ -f $d ]; then cmp -s $f $d && echo "config present, same: $(basename $f)" || echo "config present and DIFFERENT (not touched): $d"
  else cp $f $d && echo "installed config $(basename $f)"; fi; done
( cd $KG/ckpts && find . -type f ! -name MD5 | while read f; do d=$H/ckpts/${f#./}; mkdir -p $(dirname $d)
    [ -f $d ] && echo "present (not touched): $d" || { cp $f $d && echo "installed $d"; }; done )
( cd $H/ckpts && md5sum -c $KG/ckpts/MD5 2>&1 | grep -v ": OK$"; echo "lower levels checked against Torch's md5 (no lines above = equal)" )
D=$H/ckpts/ant/ant_lewm/seed42; [ -f $D/DONE ] || { echo "$(date) shipped from Torch (trained there Oct 7; grid kit)" > $D/DONE; echo "wrote $D/DONE"; }
mkdir -p $L; echo "fourroom_lewm seed 42 (plain bottom, trained here Dec 8): $(lowerdone fourroom plain && echo present || echo MISSING)"
echo "fourroom_lewm_resid seed 42: $(lowerdone fourroom resid && echo present || echo MISSING)   ant_lewm_resid seed 42: $(lowerdone ant resid && echo present || echo MISSING)"
