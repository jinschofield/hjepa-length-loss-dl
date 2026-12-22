#!/bin/bash
# Requests 4 and 5 (2026-10-22): random short-biased at BOTH levels (level 1 blocks 3/5/7 env steps 0.6/0.3/0.1, level 2 segments 1/2/3
# 0.6/0.3/0.1) trained jointly, against the flat (one-level) model trained on the same level-1 block lengths, and the flat model with
# fixed 5-step blocks through the same pipeline.  Evals: 2-level held at 2 (fd twin) on *_l2_seg; flats on *_flat (blocks of 5).
cd /scratch/js16012/tmp
L2="level2.segmentation.mode=random level2.segmentation.d_min=1 level2.segmentation.d_max=3 level2.segmentation.hist.1=0.6 level2.segmentation.hist.2=0.3 level2.segmentation.hist.3=0.1"
L1FIX="level1.segmentation.mode=fixed level1.segmentation.stride=5"
export PART=a100_cds,h200_cds,l40s_public,h200_public
bash launch_joint.sh ant seg12_rand_short  ant_hjepa_l2_seg12 "$L2"                 10 ant_l2_seg 2
bash launch_joint.sh ant lewm_seg1_short   ant_lewm_seg1      ""                    10 ant_flat   5
bash launch_joint.sh ant lewm_seg1_fixed5  ant_lewm_seg1      "$L1FIX"              10 ant_flat   5
export PART=h200_cds,h200_public,a100_cds
bash launch_joint.sh pusht pusht_seg12_rand_short pusht_hjepa_l2_seg12 "$L2 resume_every_n_steps=500"     4 pusht_l2_seg 2
bash launch_joint.sh pusht pusht_lewm_seg1_short  pusht_lewm_seg1      "resume_every_n_steps=500"         4 pusht_flat   5
bash launch_joint.sh pusht pusht_lewm_seg1_fixed5 pusht_lewm_seg1      "$L1FIX resume_every_n_steps=500"  4 pusht_flat   5
