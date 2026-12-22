# bm16 matrix status (2026-12-18 04:32; regenerated at the end of each bm16 job)

Values are success % over 50 tasks, training seed 42, planner seeds 42/43/44. T = /scratch/js16012/hjepa_home/results/. A bracket is successes/finished tasks of an unfinished planner seed.

Dec 17 07:35: Scene 240-step goals are PAUSED at the floor (finished rows stay below). Held jobs cannot be released on Torch (requeue-held); Scene 240, the dimension-axis job and AntMaze 6/7 need cancel and resubmit when the author says so. Running: FourRoom far finish only (bm16_fr2_*).


### Tier 1

| cell | method | per planner seed | mean | path | job | state |
|---|---|---|---|---|---|---|
| AntMaze far 5 cells | plain + T2G | 70/60/76 | 68.7 | `T/l2o_fixed2_fd2/ant_l2_seg_d5_dc_t2g` | bm16_antd5_plain_t2g 26870625 | done |
| AntMaze far 5 cells | both + T2G | 60/62/56 | 59.3 | `T/l2o_fact_uni_resid_fd2/ant_l2_seg_d5_dc_t2g` | bm16_antd5_both_t2g 26870626 | done |
| FourRoom normal | residual (four-variant row) | 98/98/100 | 98.7 | `T/fourroom_l2o_fact_fixed2_resid_fd2/fourroom_l2_seg` | bm16_fr_* | done |
| FourRoom normal | plain + T2G | 100/100/100 | 100.0 | `T/fourroom_l2o_fixed2_fd2/fourroom_l2_seg_dc_t2g` | bm16_fr_* | done |
| FourRoom normal | plain + podreg | 100/100/100 | 100.0 | `T/fourroom_l2o_fixed2_fd2/fourroom_l2_seg_dc_podreg` | bm16_fr_* | done |
| FourRoom normal | plain + in-model (td1) | 92/90/98 | 93.3 | `T/fourroom_l2o_fixed2_td1_fd2/fourroom_l2_seg` | bm16_fr_* | done |
| FourRoom normal | both + QRL | 100/100/100 | 100.0 | `T/fourroom_l2o_fact_uni_resid_fd2/fourroom_l2_seg_dc_qrl` | bm16_fr_* | done |
| FourRoom normal | both + T2G | 100/100/100 | 100.0 | `T/fourroom_l2o_fact_uni_resid_fd2/fourroom_l2_seg_dc_t2g` | bm16_fr_* | done |
| FourRoom far 3 doors | plain + T2G | 40/40/38 | 39.3 | `T/fourroom_l2o_fixed2_fd2/far_c3_dc_t2g` | bm16_fr_* | done |
| FourRoom far 3 doors | plain + podreg | 16/18/20 | 18.0 | `T/fourroom_l2o_fixed2_fd2/far_c3_dc_podreg` | bm16_fr_* | done |
| FourRoom far 3 doors | plain + in-model (td1) | 4/2/6 | 4.0 | `T/fourroom_l2o_fixed2_td1_fd2/gpu_c3` | bm16_fr_* | done |
| FourRoom far 3 doors | both + QRL | 58/58/72 | 62.7 | `T/fourroom_l2o_fact_uni_resid_fd2/far_c3_dc_qrl` | bm16_fr_* | done |
| FourRoom far 3 doors | both + T2G | 100/100/98 | 99.3 | `T/fourroom_l2o_fact_uni_resid_fd2/far_c3_dc_t2g` | bm16_fr_* | done |

### Tier 2

| cell | method | per planner seed | mean | path | job | state |
|---|---|---|---|---|---|---|
| Push-T | plain + CRL | 22/40/28 | 30.0 | `T/pusht_l2o_fixed2_fd2/pusht_l2_seg_dc_crl` | bm16_hev_pusht 26870628 | done |
| Push-T | plain + HILP | 56/52/50 | 52.7 | `T/pusht_l2o_fixed2_fd2/pusht_l2_seg_dc_hilp` | bm16_hev_pusht 26870628 | done |
| Push-T | plain + podreg | 46/48/36 | 43.3 | `T/pusht_l2o_fixed2_fd2/pusht_l2_seg_dc_podreg` | bm16_hev_pusht 26870628 | done |
| Push-T | plain + in-model (td1) | 44/38/38 | 40.0 | `T/pusht_l2o_fixed2_td1_fd2/pusht_l2_seg` | bm16_td1eval 26870633 | done |
| Cube | plain + CRL | 20/32/30 | 27.3 | `T/cube_l2o_fixed2_fd2/cube_l2_seg_dc_crl` | bm16_hev_cube 26870630 | done |
| Cube | plain + HILP | 42/46/52 | 46.7 | `T/cube_l2o_fixed2_fd2/cube_l2_seg_dc_hilp` | bm16_hev_cube 26870630 | done |
| Cube | plain + podreg | 30/34/32 | 32.0 | `T/cube_l2o_fixed2_fd2/cube_l2_seg_dc_podreg` | bm16_hev_cube 26870630 | done |
| Cube | plain + in-model (td1) | 40/44/44 | 42.7 | `T/cube_l2o_fixed2_td1_fd2/cube_l2_seg` | bm16_td1eval 26870633 | done |

### Tier 3: Scene (20-step goals)

| cell | method | per planner seed | mean | path | job | state |
|---|---|---|---|---|---|---|
| Scene (20-step goals) | plain | 48/52/48 | 49.3 | `T/scene_l2o_fixed2_fd2/scene_l2_seg` | existing | done |
| Scene (20-step goals) | length | 36/42/44 | 40.7 | `T/scene_l2o_rand_uni_fd2/scene_l2_seg` | existing | done |
| Scene (20-step goals) | residual | 36/42/48 | 42.0 | `T/scene_l2o_fact_fixed2_resid_fd2/scene_l2_seg` | existing | done |
| Scene (20-step goals) | both | 38/46/56 | 46.7 | `T/scene_l2o_fact_uni_resid_fd2/scene_l2_seg` | existing | done |
| Scene (20-step goals) | plain + CRL | 40/46/46 | 44.0 | `T/scene_l2o_fixed2_fd2/scene_l2_seg_dc_crl` | bm16_hev_scene 26870635 | done |
| Scene (20-step goals) | plain + QRL | 42/50/42 | 44.7 | `T/scene_l2o_fixed2_fd2/scene_l2_seg_dc_qrl` | bm16_hev_scene 26870635 | done |
| Scene (20-step goals) | plain + HILP | 48/46/48 | 47.3 | `T/scene_l2o_fixed2_fd2/scene_l2_seg_dc_hilp` | bm16_hev_scene 26870635 | done |
| Scene (20-step goals) | plain + T2G | 48/42/38 | 42.7 | `T/scene_l2o_fixed2_fd2/scene_l2_seg_dc_t2g` | bm16_hev_scene 26870635 | done |
| Scene (20-step goals) | plain + podreg | 46/44/44 | 44.7 | `T/scene_l2o_fixed2_fd2/scene_l2_seg_dc_podreg` | bm16_hev_scene 26870635 | done |
| Scene (20-step goals) | plain + in-model (td1) | 46/48/40 | 44.7 | `T/scene_l2o_fixed2_td1_fd2/scene_l2_seg` | bm16_td1eval 26870633 | done |
| Scene (20-step goals) | both + QRL | 46/56/44 | 48.7 | `T/scene_l2o_fact_uni_resid_fd2/scene_l2_seg_dc_qrl` | bm16_hev_scene 26870635 | done |
| Scene (20-step goals) | both + T2G | 42/40/48 | 43.3 | `T/scene_l2o_fact_uni_resid_fd2/scene_l2_seg_dc_t2g` | bm16_hev_scene 26870635 | done |

### Tier 3: Scene (80-step goals)

| cell | method | per planner seed | mean | path | job | state |
|---|---|---|---|---|---|---|
| Scene (80-step goals) | plain | 12/14/8 | 11.3 | `T/scene_l2o_fixed2_fd2/scene_l2_seg_o80` | existing | done |
| Scene (80-step goals) | length | 10/12/14 | 12.0 | `T/scene_l2o_rand_uni_fd2/scene_l2_seg_o80` | existing | done |
| Scene (80-step goals) | residual | 14/14/18 | 15.3 | `T/scene_l2o_fact_fixed2_resid_fd2/scene_l2_seg_o80` | existing | done |
| Scene (80-step goals) | both | 16/14/16 | 15.3 | `T/scene_l2o_fact_uni_resid_fd2/scene_l2_seg_o80` | existing | done |
| Scene (80-step goals) | plain + CRL | 12/12/10 | 11.3 | `T/scene_l2o_fixed2_fd2/scene_l2_seg_o80_dc_crl` | bm16_hev_scene 26870635 | done |
| Scene (80-step goals) | plain + QRL | 12/18/18 | 16.0 | `T/scene_l2o_fixed2_fd2/scene_l2_seg_o80_dc_qrl` | bm16_hev_scene 26870635 | done |
| Scene (80-step goals) | plain + HILP | 8/14/12 | 11.3 | `T/scene_l2o_fixed2_fd2/scene_l2_seg_o80_dc_hilp` | bm16_hev_scene 26870635 | done |
| Scene (80-step goals) | plain + T2G | 10/14/14 | 12.7 | `T/scene_l2o_fixed2_fd2/scene_l2_seg_o80_dc_t2g` | bm16_hev_scene 26870635 | done |
| Scene (80-step goals) | plain + podreg | 14/14/14 | 14.0 | `T/scene_l2o_fixed2_fd2/scene_l2_seg_o80_dc_podreg` | bm16_hev_scene 26870635 | done |
| Scene (80-step goals) | plain + in-model (td1) | 10/16/16 | 14.0 | `T/scene_l2o_fixed2_td1_fd2/scene_l2_seg_o80` | bm16_td1eval 26870633 | done |
| Scene (80-step goals) | both + QRL | 16/18/8 | 14.0 | `T/scene_l2o_fact_uni_resid_fd2/scene_l2_seg_o80_dc_qrl` | bm16_hev_scene 26870635 | done |
| Scene (80-step goals) | both + T2G | 20/12/18 | 16.7 | `T/scene_l2o_fact_uni_resid_fd2/scene_l2_seg_o80_dc_t2g` | bm16_hev_scene 26870635 | done |

### Both + QRL cells moved from the low-priority account

| cell | method | per planner seed | mean | path | job | state |
|---|---|---|---|---|---|---|
| AntMaze normal | both + QRL | 76/84/72 | 77.3 | `T/l2o_fact_uni_resid_fd2/ant_l2_seg_dc_qrl` | bm16_both_qrl_ant 26884373 | done |
| AntMaze far 5 cells | both + QRL | 52/52/66 | 56.7 | `T/l2o_fact_uni_resid_fd2/ant_l2_seg_d5_dc_qrl` | bm16_both_qrl_antd5 26910587 | done |
| Push-T | both + QRL | 38/38/32 | 36.0 | `T/pusht_l2o_fact_uni_resid_fd2/pusht_l2_seg_dc_qrl` | bm16_both_qrl_pusht 26884375 | done |

### Scene long goals: Scene (160-step goals)

| cell | method | per planner seed | mean | path | job | state |
|---|---|---|---|---|---|---|
| Scene (160-step goals) | plain | 4/2/2 | 2.7 | `T/scene_l2o_fixed2_fd2/scene_l2_seg_o160` | bm16_scene_o160_1 26887011, bm16_scene_o160_2 26887012, bm16_scene_o160_3 26887013 | done |
| Scene (160-step goals) | length | 8/10/4 | 7.3 | `T/scene_l2o_rand_uni_fd2/scene_l2_seg_o160` | bm16_scene_o160_1 26887011, bm16_scene_o160_2 26887012, bm16_scene_o160_3 26887013 | done |
| Scene (160-step goals) | residual | 6/0/10 | 5.3 | `T/scene_l2o_fact_fixed2_resid_fd2/scene_l2_seg_o160` | bm16_scene_o160_1 26887011, bm16_scene_o160_2 26887012, bm16_scene_o160_3 26887013 | done |
| Scene (160-step goals) | both | 8/8/6 | 7.3 | `T/scene_l2o_fact_uni_resid_fd2/scene_l2_seg_o160` | bm16_scene_o160_1 26887011, bm16_scene_o160_2 26887012, bm16_scene_o160_3 26887013 | done |
| Scene (160-step goals) | plain + CRL | 6/4/8 | 6.0 | `T/scene_l2o_fixed2_fd2/scene_l2_seg_o160_dc_crl` | bm16_scene_o160_1 26887011, bm16_scene_o160_2 26887012, bm16_scene_o160_3 26887013 | done |
| Scene (160-step goals) | plain + QRL | 2/4/6 | 4.0 | `T/scene_l2o_fixed2_fd2/scene_l2_seg_o160_dc_qrl` | bm16_scene_o160_1 26887011, bm16_scene_o160_2 26887012, bm16_scene_o160_3 26887013 | done |
| Scene (160-step goals) | plain + HILP | 4/8/8 | 6.7 | `T/scene_l2o_fixed2_fd2/scene_l2_seg_o160_dc_hilp` | bm16_scene_o160_1 26887011, bm16_scene_o160_2 26887012, bm16_scene_o160_3 26887013 | done |
| Scene (160-step goals) | plain + T2G | 0/4/4 | 2.7 | `T/scene_l2o_fixed2_fd2/scene_l2_seg_o160_dc_t2g` | bm16_scene_o160_1 26887011, bm16_scene_o160_2 26887012, bm16_scene_o160_3 26887013 | done |
| Scene (160-step goals) | plain + podreg | 2/2/6 | 3.3 | `T/scene_l2o_fixed2_fd2/scene_l2_seg_o160_dc_podreg` | bm16_scene_o160_1 26887011, bm16_scene_o160_2 26887012, bm16_scene_o160_3 26887013 | done |
| Scene (160-step goals) | both + QRL | 10/4/6 | 6.7 | `T/scene_l2o_fact_uni_resid_fd2/scene_l2_seg_o160_dc_qrl` | bm16_scene_o160_1 26887011, bm16_scene_o160_2 26887012, bm16_scene_o160_3 26887013 | done |
| Scene (160-step goals) | both + T2G | 8/6/4 | 6.0 | `T/scene_l2o_fact_uni_resid_fd2/scene_l2_seg_o160_dc_t2g` | bm16_scene_o160_1 26887011, bm16_scene_o160_2 26887012, bm16_scene_o160_3 26887013 | done |

### Scene long goals: Scene (240-step goals)

| cell | method | per planner seed | mean | path | job | state |
|---|---|---|---|---|---|---|
| Scene (240-step goals) | plain | 0/0/0 | 0.0 | `T/scene_l2o_fixed2_fd2/scene_l2_seg_o240` | bm16_scene_o240_1 26887014, bm16_scene_o240_2 26887015, bm16_scene_o240_3 26887016 | done |
| Scene (240-step goals) | length | 4/2/0 | 2.0 | `T/scene_l2o_rand_uni_fd2/scene_l2_seg_o240` | bm16_scene_o240_1 26887014, bm16_scene_o240_2 26887015, bm16_scene_o240_3 26887016 | done |
| Scene (240-step goals) | residual | 0/2/0 | 0.7 | `T/scene_l2o_fact_fixed2_resid_fd2/scene_l2_seg_o240` | bm16_scene_o240_1 26887014, bm16_scene_o240_2 26887015, bm16_scene_o240_3 26887016 | done |
| Scene (240-step goals) | both | 2/2/0 | 1.3 | `T/scene_l2o_fact_uni_resid_fd2/scene_l2_seg_o240` | bm16_scene_o240_1 26887014, bm16_scene_o240_2 26887015, bm16_scene_o240_3 26887016 | done |
| Scene (240-step goals) | plain + CRL | [0/0 tasks] [0/0 tasks] [0/0 tasks] | - | `T/scene_l2o_fixed2_fd2/scene_l2_seg_o240_dc_crl` | bm16_scene_o240_1 26887014, bm16_scene_o240_2 26887015, bm16_scene_o240_3 26887016 | PAUSED at the floor (26887014 requeued+held on Dec 17 07:35, chain 26887015/26887016 behind it; not dropped, resumes by task chunk when slots are free) |
| Scene (240-step goals) | plain + QRL | [0/16 tasks] [0/17 tasks] [0/16 tasks] | - | `T/scene_l2o_fixed2_fd2/scene_l2_seg_o240_dc_qrl` | bm16_scene_o240_1 26887014, bm16_scene_o240_2 26887015, bm16_scene_o240_3 26887016 | PAUSED at the floor (26887014 requeued+held on Dec 17 07:35, chain 26887015/26887016 behind it; not dropped, resumes by task chunk when slots are free) |
| Scene (240-step goals) | plain + HILP | [0/0 tasks] [0/0 tasks] [0/0 tasks] | - | `T/scene_l2o_fixed2_fd2/scene_l2_seg_o240_dc_hilp` | bm16_scene_o240_1 26887014, bm16_scene_o240_2 26887015, bm16_scene_o240_3 26887016 | PAUSED at the floor (26887014 requeued+held on Dec 17 07:35, chain 26887015/26887016 behind it; not dropped, resumes by task chunk when slots are free) |
| Scene (240-step goals) | plain + T2G | [0/0 tasks] [0/0 tasks] [0/0 tasks] | - | `T/scene_l2o_fixed2_fd2/scene_l2_seg_o240_dc_t2g` | bm16_scene_o240_1 26887014, bm16_scene_o240_2 26887015, bm16_scene_o240_3 26887016 | PAUSED at the floor (26887014 requeued+held on Dec 17 07:35, chain 26887015/26887016 behind it; not dropped, resumes by task chunk when slots are free) |
| Scene (240-step goals) | plain + podreg | [0/0 tasks] [0/0 tasks] [0/0 tasks] | - | `T/scene_l2o_fixed2_fd2/scene_l2_seg_o240_dc_podreg` | bm16_scene_o240_1 26887014, bm16_scene_o240_2 26887015, bm16_scene_o240_3 26887016 | PAUSED at the floor (26887014 requeued+held on Dec 17 07:35, chain 26887015/26887016 behind it; not dropped, resumes by task chunk when slots are free) |
| Scene (240-step goals) | both + QRL | [0/0 tasks] [0/0 tasks] [0/0 tasks] | - | `T/scene_l2o_fact_uni_resid_fd2/scene_l2_seg_o240_dc_qrl` | bm16_scene_o240_1 26887014, bm16_scene_o240_2 26887015, bm16_scene_o240_3 26887016 | PAUSED at the floor (26887014 requeued+held on Dec 17 07:35, chain 26887015/26887016 behind it; not dropped, resumes by task chunk when slots are free) |
| Scene (240-step goals) | both + T2G | [0/0 tasks] [0/0 tasks] [0/0 tasks] | - | `T/scene_l2o_fact_uni_resid_fd2/scene_l2_seg_o240_dc_t2g` | bm16_scene_o240_1 26887014, bm16_scene_o240_2 26887015, bm16_scene_o240_3 26887016 | PAUSED at the floor (26887014 requeued+held on Dec 17 07:35, chain 26887015/26887016 behind it; not dropped, resumes by task chunk when slots are free) |

### AntMaze beyond 5 cells: AntMaze 6 cells

| cell | method | per planner seed | mean | path | job | state |
|---|---|---|---|---|---|---|
| AntMaze 6 cells | plain | [0/0 tasks] [0/0 tasks] [0/0 tasks] | - | `T/l2o_fixed2_fd2/ant_l2_seg_c6` | bm16_a67_c6_plain | pending |
| AntMaze 6 cells | length | [0/0 tasks] [0/0 tasks] [0/0 tasks] | - | `T/l2o_rand_uni_fd2/ant_l2_seg_c6` | bm16_a67_c6_length 26886384 | pending |
| AntMaze 6 cells | residual | [1/16 tasks] [0/16 tasks] [0/16 tasks] | - | `T/l2o_fact_fixed2_resid_fd2/ant_l2_seg_c6` | bm16_a67_c6_resid 26886385 | partial, queued; HELD (AntMaze 6/7 on hold, or to resubmit on release) |
| AntMaze 6 cells | both | [0/0 tasks] [0/0 tasks] [0/0 tasks] | - | `T/l2o_fact_uni_resid_fd2/ant_l2_seg_c6` | bm16_a67_c6_both | pending |
| AntMaze 6 cells | plain + CRL | [0/0 tasks] [0/0 tasks] [0/0 tasks] | - | `T/l2o_fixed2_fd2/ant_l2_seg_c6_dc_crl` | bm16_a67_c6_plain_crl 26886371 | pending |
| AntMaze 6 cells | plain + QRL | 54/60/62 | 58.7 | `T/l2o_fixed2_fd2/ant_l2_seg_c6_dc_qrl` | bm16_a67_c6_plain_qrl | done |
| AntMaze 6 cells | plain + HILP | [0/0 tasks] [0/0 tasks] [0/0 tasks] | - | `T/l2o_fixed2_fd2/ant_l2_seg_c6_dc_hilp` | bm16_a67_c6_plain_hilp 26886372 | pending |
| AntMaze 6 cells | plain + T2G | [0/0 tasks] [0/0 tasks] [0/0 tasks] | - | `T/l2o_fixed2_fd2/ant_l2_seg_c6_dc_t2g` | bm16_a67_c6_plain_t2g 26887017 | pending |
| AntMaze 6 cells | plain + podreg | [0/0 tasks] [0/0 tasks] [0/0 tasks] | - | `T/l2o_fixed2_fd2/ant_l2_seg_c6_dc_podreg` | bm16_a67_c6_plain_podreg 26887049 | pending |
| AntMaze 6 cells | plain + in-model (td1) | [0/17 tasks] [1/17 tasks] [1/17 tasks] | - | `T/l2o_fixed2_td1_fd2/ant_l2_seg_c6` | bm16_a67_c6_plain_td1 26886388 | partial, queued; HELD (AntMaze 6/7 on hold, or to resubmit on release) |
| AntMaze 6 cells | both + QRL | 56/36/52 | 48.0 | `T/l2o_fact_uni_resid_fd2/ant_l2_seg_c6_dc_qrl` | bm16_a67_c6_both_qrl | done |
| AntMaze 6 cells | both + T2G | [0/0 tasks] [0/0 tasks] [0/0 tasks] | - | `T/l2o_fact_uni_resid_fd2/ant_l2_seg_c6_dc_t2g` | bm16_a67_c6_both_t2g 26886389 | pending |

### AntMaze beyond 5 cells: AntMaze 7 cells

| cell | method | per planner seed | mean | path | job | state |
|---|---|---|---|---|---|---|
| AntMaze 7 cells | plain | 2/4/8 | 4.7 | `T/l2o_fixed2_fd2/ant_l2_seg_d7` | bm16_a67_d7_plain | done |
| AntMaze 7 cells | length | 0/0/0 | 0.0 | `T/l2o_rand_uni_fd2/ant_l2_seg_d7` | bm16_a67_d7_length | done |
| AntMaze 7 cells | residual | 0/0/0 | 0.0 | `T/l2o_fact_fixed2_resid_fd2/ant_l2_seg_d7` | bm16_a67_d7_resid | done |
| AntMaze 7 cells | both | 4/4/8 | 5.3 | `T/l2o_fact_uni_resid_fd2/ant_l2_seg_d7` | bm16_a67_d7_both | done |
| AntMaze 7 cells | plain + CRL | [0/0 tasks] [0/0 tasks] [0/0 tasks] | - | `T/l2o_fixed2_fd2/ant_l2_seg_d7_dc_crl` | bm16_a67_d7_plain_crl 26886382 | pending |
| AntMaze 7 cells | plain + QRL | 72/70/76 | 72.7 | `T/l2o_fixed2_fd2/ant_l2_seg_d7_dc_qrl` | bm16_a67_d7_plain_qrl | done |
| AntMaze 7 cells | plain + HILP | [0/0 tasks] [0/0 tasks] [0/0 tasks] | - | `T/l2o_fixed2_fd2/ant_l2_seg_d7_dc_hilp` | bm16_a67_d7_plain_hilp 26886383 | pending |
| AntMaze 7 cells | plain + T2G | [0/0 tasks] [0/0 tasks] [0/0 tasks] | - | `T/l2o_fixed2_fd2/ant_l2_seg_d7_dc_t2g` | bm16_a67_d7_plain_t2g 26886390 | pending; HELD (AntMaze 6/7 on hold, or to resubmit on release) |
| AntMaze 7 cells | plain + podreg | [0/0 tasks] [0/0 tasks] [0/0 tasks] | - | `T/l2o_fixed2_fd2/ant_l2_seg_d7_dc_podreg` | bm16_a67_d7_plain_podreg 26887050 | pending |
| AntMaze 7 cells | plain + in-model (td1) | [0/0 tasks] [0/0 tasks] [0/0 tasks] | - | `T/l2o_fixed2_td1_fd2/ant_l2_seg_d7` | bm16_a67_d7_plain_td1 26887056 | pending |
| AntMaze 7 cells | both + QRL | [0/0 tasks] [0/0 tasks] [0/0 tasks] | - | `T/l2o_fact_uni_resid_fd2/ant_l2_seg_d7_dc_qrl` | bm16_a67_d7_both_qrl 26886393 | pending; HELD (AntMaze 6/7 on hold, or to resubmit on release) |
| AntMaze 7 cells | both + T2G | [0/0 tasks] [0/0 tasks] [0/0 tasks] | - | `T/l2o_fact_uni_resid_fd2/ant_l2_seg_d7_dc_t2g` | bm16_a67_d7_both_t2g 26886401 | pending |

### FourRoom far (3 doors): rows that already exist as files on Torch (not bm16 jobs)

| method | per planner seed | mean | path (p42, p43, p44 /metrics.yaml inside) | state |
|---|---|---|---|---|
| both, no head | 74/60/70 | 68.0 | /scratch/js16012/hjepa_home/results/fourroom_l2o_fact_uni_resid_fd2/cpu_c3 | done |
| plain, no head | 2/2/0 | 1.3 | /scratch/js16012/hjepa_home/results/fourroom_l2o_fixed2_fd2/cpu_c3 | done |
| plain + QRL | 48/42/46 | 45.3 | /scratch/js16012/burst_results/fourroom_l2o_fixed2_fd2/far_c3_dc_qrl | done (Bursting run, copied to Torch) |
| plain + HILP | 48/42/46 | 45.3 | /scratch/js16012/burst_results/fourroom_l2o_fixed2_fd2/far_c3_dc_hilp | done (Bursting; same per-seed numbers as QRL, files differ) |
| plain + CRL | 4/6/4 | 4.7 | /scratch/js16012/burst_results/fourroom_l2o_fixed2_fd2/far_c3_dc_crl | done (Bursting) |

FourRoom far plain + T2G and both + T2G: finishing in jobs bm16_fr2_* (26929866-26929871), one planner seed per job, three lanes.

---

### FourRoom far (3 doors) follow-ups (Dec 17 2026)

Pre-registration: /scratch/js16012/tmp/bypass/t2g_both_prediction_dec13.md (Dec 17 block). 50 tasks, planner seeds 42/43/44, success %. Paired bootstrap over tasks (10,000 resamples), difference in points with a 95% interval; * = interval excludes 0.

#### Cells

| cell | mean (planner 42/43/44) | path |
|---|---|---|
| both, no head | 68.0 (74/60/70) | `/scratch/js16012/hjepa_home/results/fourroom_l2o_fact_uni_resid_fd2/cpu_c3` |
| both + QRL added (w 1, pow 2) | 62.7 (58/58/72) | `/scratch/js16012/hjepa_home/results/fourroom_l2o_fact_uni_resid_fd2/far_c3_dc_qrl` |
| both + T2G replace (pow 1) | 99.3 (100/100/98) | `/scratch/js16012/hjepa_home/results/fourroom_l2o_fact_uni_resid_fd2/far_c3_dc_t2g` |
| A1 both + QRL replace, pow 1 | 100.0 (100/100/100) | `/scratch/js16012/hjepa_home/results/fourroom_l2o_fact_uni_resid_fd2/far_c3_dc_qrl_rp1` |
| A2 both + QRL replace, pow 2 | not finished | `/scratch/js16012/hjepa_home/results/fourroom_l2o_fact_uni_resid_fd2/far_c3_dc_qrl_rp2` |
| plain, no head | 1.3 (2/2/0) | `/scratch/js16012/hjepa_home/results/fourroom_l2o_fixed2_fd2/cpu_c3` |
| plain + QRL added (Bursting) | 45.3 (48/42/46) | `/scratch/js16012/burst_results/fourroom_l2o_fixed2_fd2/far_c3_dc_qrl` |
| plain + T2G replace | 39.3 (40/40/38) | `/scratch/js16012/hjepa_home/results/fourroom_l2o_fixed2_fd2/far_c3_dc_t2g` |
| A3 plain + QRL replace, pow 1 | not finished | `/scratch/js16012/hjepa_home/results/fourroom_l2o_fixed2_fd2/far_c3_dc_qrl_rp1` |
| ts43 both, no head | not finished | `/scratch/js16012/hjepa_home/results/fourroom_l2o_fact_uni_resid_ts43_fd2/far_c3` |
| ts43 both + T2G replace | not finished | `/scratch/js16012/hjepa_home/results/fourroom_l2o_fact_uni_resid_ts43_fd2/far_c3_dc_t2g` |
| ts43 plain, no head | 1.3 (2/2/0) | `/scratch/js16012/burst_results/fourroom_l2o_fixed2_ts43_fd2/far_c3` |
| ts43 plain + T2G replace | not finished | `/scratch/js16012/hjepa_home/results/fourroom_l2o_fixed2_ts43_fd2/far_c3_dc_t2g` |
| ts44 both, no head | 70.7 (68/70/74) | `/scratch/js16012/burst_results/fourroom_l2o_fact_uni_resid_ts44_fd2/far_c3` |
| ts44 both + T2G replace | not finished | `/scratch/js16012/hjepa_home/results/fourroom_l2o_fact_uni_resid_ts44_fd2/far_c3_dc_t2g` |
| ts44 plain, no head | 0.0 (0/0/0) | `/scratch/js16012/burst_results/fourroom_l2o_fixed2_ts44_fd2/far_c3` |
| ts44 plain + T2G replace | not finished | `/scratch/js16012/hjepa_home/results/fourroom_l2o_fixed2_ts44_fd2/far_c3_dc_t2g` |

#### Paired comparisons

| comparison | difference |
|---|---|
| (A1 both + QRL replace, pow 1) - (both + QRL added (w 1, pow 2)) | +37.3 [+27.3, +47.3] * |
| (both + T2G replace (pow 1)) - (A1 both + QRL replace, pow 1) | -0.7 [-2.0, +0.0] |
| (A2 both + QRL replace, pow 2) - (A1 both + QRL replace, pow 1) | not finished |
| (A2 both + QRL replace, pow 2) - (both + QRL added (w 1, pow 2)) | not finished |
| (A1 both + QRL replace, pow 1) - (both, no head) | +32.0 [+22.0, +41.3] * |
| (A3 plain + QRL replace, pow 1) - (plain + QRL added (Bursting)) | not finished |
| (A3 plain + QRL replace, pow 1) - (plain + T2G replace) | not finished |
| (A1 both + QRL replace, pow 1) - (A3 plain + QRL replace, pow 1) | not finished |
| (ts43 both + T2G replace) - (ts43 plain + T2G replace) | not finished |
| (ts44 both + T2G replace) - (ts44 plain + T2G replace) | not finished |
| (ts43 both + T2G replace) - (ts43 both, no head) | not finished |
| (ts44 both + T2G replace) - (ts44 both, no head) | not finished |
