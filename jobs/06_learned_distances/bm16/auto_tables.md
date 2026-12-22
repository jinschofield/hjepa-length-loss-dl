### A. The four H-JEPA variants (no learned distance)

| environment | method | seed 42: mean (planner 42/43/44) and path | other training seeds (mean) |
|---|---|---|---|
| AntMaze normal | plain | 42.0 (50/38/38) `T/l2o_fixed2_fd2/ant_l2_seg` | 43: 43.3 (44/48/38); 44: 20.0 (22/20/18) |
| AntMaze normal | length | 51.3 (48/52/54) `T/l2o_rand_uni_fd2/ant_l2_seg` | 43: 72.7 (68/76/74); 44: 68.7 (68/78/60) |
| AntMaze normal | residual | 51.3 (46/52/56) `T/l2o_fact_fixed2_resid_fd2/ant_l2_seg` | 43: 52.7 (48/56/54); 44: 43.3 (44/42/44) |
| AntMaze normal | both | 72.7 (80/66/72) `T/l2o_fact_uni_resid_fd2/ant_l2_seg` | 43: 65.3 (64/68/64); 44: 71.3 (68/68/78) |
| AntMaze far 5 cells | plain | 8.7 (8/10/8) `T/l2o_fixed2_fd2/ant_l2_seg_d5` | 43: 10.7 (8/12/12); 44: 0.7 (2/0/0) |
| AntMaze far 5 cells | length | 4.7 (8/2/4) `T/l2o_rand_uni_fd2/ant_l2_seg_d5` | 43: 8.0 (12/6/6); 44: 13.3 (12/12/16) |
| AntMaze far 5 cells | residual | 5.3 (6/4/6) `T/l2o_fact_fixed2_resid_fd2/ant_l2_seg_d5` | 43: 10.7 (14/6/12); 44: 4.7 (6/4/4) |
| AntMaze far 5 cells | both | 28.7 (32/30/24) `T/l2o_fact_uni_resid_fd2/ant_l2_seg_d5` | 43: 33.3 (38/32/30); 44: 40.0 (34/46/40) |
| AntMaze 6 cells | plain | 4.7 (2/6/6) `B/l2o_fixed2_fd2/ant_l2_seg_c6_burst` | 43: missing; 44: missing |
| AntMaze 6 cells | length | missing | 43: missing; 44: missing |
| AntMaze 6 cells | residual | missing | 43: missing; 44: missing |
| AntMaze 6 cells | both | 6.0 (8/2/8) `B/l2o_fact_uni_resid_fd2/ant_l2_seg_c6_burst` | 43: missing; 44: missing |
| AntMaze 7 cells | plain | 4.7 (2/4/8) `T/l2o_fixed2_fd2/ant_l2_seg_d7` | 43: missing; 44: missing |
| AntMaze 7 cells | length | 0.0 (0/0/0) `T/l2o_rand_uni_fd2/ant_l2_seg_d7` | 43: missing; 44: missing |
| AntMaze 7 cells | residual | 0.0 (0/0/0) `T/l2o_fact_fixed2_resid_fd2/ant_l2_seg_d7` | 43: missing; 44: missing |
| AntMaze 7 cells | both | 5.3 (4/4/8) `T/l2o_fact_uni_resid_fd2/ant_l2_seg_d7` | 43: missing; 44: missing |
| FourRoom normal | plain | 67.3 (64/68/70) `T/fourroom_l2o_fixed2_fd2/fourroom_l2_seg` | 43: 75.3 (76/74/76); 44: 67.3 (66/62/74) |
| FourRoom normal | length | 98.0 (98/98/98) `T/fourroom_l2o_rand_uni_fd2/fourroom_l2_seg` | 43: 85.3 (84/86/86); 44: 82.7 (84/84/80) |
| FourRoom normal | residual | missing | 43: 99.3 (98/100/100); 44: missing |
| FourRoom normal | both | 100.0 (100/100/100) `T/fourroom_l2o_fact_uni_resid_fd2/fourroom_l2_seg` | 43: 100.0 (100/100/100); 44: 100.0 (100/100/100) |
| FourRoom far 3 doors | plain | 1.3 (2/2/0) `T/fourroom_l2o_fixed2_fd2/cpu_c3` | 43: 1.3 (2/2/0); 44: 0.0 (0/0/0) |
| FourRoom far 3 doors | length | 0.7 (0/2/0) `T/fourroom_l2o_rand_uni_fd2/cpu_c3` | 43: 1.3 (0/0/4); 44: 0.7 (2/0/0) |
| FourRoom far 3 doors | residual | 24.0 (22/28/22) `T/fourroom_l2o_fact_fixed2_resid_fd2/cpu_c3` | 43: 30.0 (28/28/34); 44: 25.3 (24/28/24) |
| FourRoom far 3 doors | both | 68.0 (74/60/70) `T/fourroom_l2o_fact_uni_resid_fd2/cpu_c3` | 43: missing; 44: 70.7 (68/70/74) |
| Push-T | plain | 37.3 (44/32/36) `T/pusht_l2o_fixed2_fd2/pusht_l2_seg` | 43: 38.0 (44/34/36); 44: 42.7 (44/46/38) |
| Push-T | length | 39.3 (36/46/36) `T/pusht_l2o_rand_uni_fd2/pusht_l2_seg` | 43: 38.7 (44/36/36); 44: 33.3 (40/32/28) |
| Push-T | residual | 45.3 (44/40/52) `T/pusht_l2o_fact_fixed2_resid_fd2/pusht_l2_seg` | 43: 51.3 (46/60/48); 44: 46.0 (42/56/40) |
| Push-T | both | 43.3 (44/42/44) `T/pusht_l2o_fact_uni_resid_fd2/pusht_l2_seg` | 43: 44.0 (46/40/46); 44: 49.3 (46/54/48) |
| Cube | plain | 44.7 (40/48/46) `T/cube_l2o_fixed2_fd2/cube_l2_seg` | 43: 44.7 (50/42/42); 44: 40.0 (42/34/44) |
| Cube | length | 47.3 (50/52/40) `T/cube_l2o_rand_uni_fd2/cube_l2_seg` | 43: 47.3 (40/56/46); 44: 54.7 (50/50/64) |
| Cube | residual | 53.3 (52/48/60) `T/cube_l2o_fact_fixed2_resid_fd2/cube_l2_seg` | 43: 56.7 (60/64/46); 44: 58.0 (68/50/56) |
| Cube | both | 64.0 (62/58/72) `T/cube_l2o_fact_uni_resid_fd2/cube_l2_seg` | 43: 65.3 (64/62/70); 44: 62.7 (58/62/68) |
| Scene (20-step goals) | plain | 49.3 (48/52/48) `T/scene_l2o_fixed2_fd2/scene_l2_seg` | none trained |
| Scene (20-step goals) | length | 40.7 (36/42/44) `T/scene_l2o_rand_uni_fd2/scene_l2_seg` | none trained |
| Scene (20-step goals) | residual | 42.0 (36/42/48) `T/scene_l2o_fact_fixed2_resid_fd2/scene_l2_seg` | none trained |
| Scene (20-step goals) | both | 46.7 (38/46/56) `T/scene_l2o_fact_uni_resid_fd2/scene_l2_seg` | none trained |
| Scene (80-step goals) | plain | 11.3 (12/14/8) `T/scene_l2o_fixed2_fd2/scene_l2_seg_o80` | none trained |
| Scene (80-step goals) | length | 12.0 (10/12/14) `T/scene_l2o_rand_uni_fd2/scene_l2_seg_o80` | none trained |
| Scene (80-step goals) | residual | 15.3 (14/14/18) `T/scene_l2o_fact_fixed2_resid_fd2/scene_l2_seg_o80` | none trained |
| Scene (80-step goals) | both | 15.3 (16/14/16) `T/scene_l2o_fact_uni_resid_fd2/scene_l2_seg_o80` | none trained |
| Reacher normal o50 | plain | 97.3 (96/98/98) `B/reacher_l2o_fixed2_fd2/reacher_l2_seg_o50` | none trained |
| Reacher normal o50 | length | 99.3 (100/98/100) `B/reacher_l2o_rand_uni_fd2/reacher_l2_seg_o50` | none trained |
| Reacher normal o50 | residual | 98.0 (98/98/98) `B/reacher_l2o_fact_fixed2_resid_fd2/reacher_l2_seg_o50` | none trained |
| Reacher normal o50 | both | 100.0 (100/100/100) `B/reacher_l2o_fact_uni_resid_fd2/reacher_l2_seg_o50` | none trained |
| Reacher hard o50 | plain | 60.7 (62/64/56) `B/reacher_l2o_fixed2_fd2/reacher_l2_seg_hard_o50` | none trained |
| Reacher hard o50 | length | 54.0 (62/44/56) `B/reacher_l2o_rand_uni_fd2/reacher_l2_seg_hard_o50` | none trained |
| Reacher hard o50 | residual | 55.3 (48/58/60) `B/reacher_l2o_fact_fixed2_resid_fd2/reacher_l2_seg_hard_o50` | none trained |
| Reacher hard o50 | both | 55.3 (56/58/52) `B/reacher_l2o_fact_uni_resid_fd2/reacher_l2_seg_hard_o50` | none trained |

### B. Learned distances (training seed 42)

| environment | row | mean (planner 42/43/44) and path |
|---|---|---|
| AntMaze normal | plain + CRL | 72.7 (78/72/68) `B/l2o_fixed2_fd2/ant_l2_seg_dc_crl` |
| AntMaze normal | plain + QRL | 85.3 (80/86/90) `T/l2o_fixed2_fd2/ant_l2_seg_dc_qrl` |
| AntMaze normal | plain + HILP | 76.0 (78/76/74) `B/l2o_fixed2_fd2/ant_l2_seg_dc_hilp` |
| AntMaze normal | plain + T2G | 78.0 (68/86/80) `T/l2o_fixed2_fd2/ant_l2_seg_dc_t2g` |
| AntMaze normal | plain + podreg | 74.7 (72/80/72) `T/l2o_fixed2_fd2/ant_l2_seg_dc_podreg` |
| AntMaze normal | plain + in-model (td1) | 54.0 (56/42/64) `T/l2o_fixed2_td1_fd2/ant_l2_seg` |
| AntMaze normal | both + QRL | MISSING |
| AntMaze normal | both + T2G | 68.7 (64/68/74) `T/l2o_fact_uni_resid_fd2/ant_l2_seg_dc_t2g` |
| AntMaze far 5 cells | plain + CRL | 40.0 (38/40/42) `B/l2o_fixed2_fd2/ant_l2_seg_d5_dc_crl` |
| AntMaze far 5 cells | plain + QRL | 68.7 (66/72/68) `B/l2o_fixed2_fd2/ant_l2_seg_d5_dc_qrl` |
| AntMaze far 5 cells | plain + HILP | 65.3 (64/66/66) `B/l2o_fixed2_fd2/ant_l2_seg_d5_dc_hilp` |
| AntMaze far 5 cells | plain + T2G | MISSING |
| AntMaze far 5 cells | plain + podreg | 26.7 (28/24/28) `T/l2o_fixed2_fd2/ant_l2_seg_d5_dc_podreg` |
| AntMaze far 5 cells | plain + in-model (td1) | 10.7 (12/8/12) `T/l2o_fixed2_td1_fd2/ant_l2_seg_d5` |
| AntMaze far 5 cells | both + QRL | MISSING |
| AntMaze far 5 cells | both + T2G | MISSING |
| AntMaze 6 cells | plain + CRL | MISSING |
| AntMaze 6 cells | plain + QRL | 58.7 (54/60/62) `T/l2o_fixed2_fd2/ant_l2_seg_c6_dc_qrl` |
| AntMaze 6 cells | plain + HILP | MISSING |
| AntMaze 6 cells | plain + T2G | MISSING |
| AntMaze 6 cells | plain + podreg | MISSING |
| AntMaze 6 cells | plain + in-model (td1) | MISSING |
| AntMaze 6 cells | both + QRL | 48.0 (56/36/52) `T/l2o_fact_uni_resid_fd2/ant_l2_seg_c6_dc_qrl` |
| AntMaze 6 cells | both + T2G | MISSING |
| AntMaze 7 cells | plain + CRL | MISSING |
| AntMaze 7 cells | plain + QRL | 72.7 (72/70/76) `T/l2o_fixed2_fd2/ant_l2_seg_d7_dc_qrl` |
| AntMaze 7 cells | plain + HILP | MISSING |
| AntMaze 7 cells | plain + T2G | MISSING |
| AntMaze 7 cells | plain + podreg | MISSING |
| AntMaze 7 cells | plain + in-model (td1) | MISSING |
| AntMaze 7 cells | both + QRL | MISSING |
| AntMaze 7 cells | both + T2G | MISSING |
| FourRoom normal | plain + CRL | 86.7 (86/86/88) `B/fourroom_l2o_fixed2_fd2/fourroom_l2_seg_dc_crl` |
| FourRoom normal | plain + QRL | 100.0 (100/100/100) `B/fourroom_l2o_fixed2_fd2/fourroom_l2_seg_dc_qrl` |
| FourRoom normal | plain + HILP | 100.0 (100/100/100) `B/fourroom_l2o_fixed2_fd2/fourroom_l2_seg_dc_hilp` |
| FourRoom normal | plain + T2G | MISSING |
| FourRoom normal | plain + podreg | MISSING |
| FourRoom normal | plain + in-model (td1) | MISSING |
| FourRoom normal | both + QRL | MISSING |
| FourRoom normal | both + T2G | MISSING |
| FourRoom far 3 doors | plain + CRL | 4.7 (4/6/4) `B/fourroom_l2o_fixed2_fd2/far_c3_dc_crl` |
| FourRoom far 3 doors | plain + QRL | 45.3 (48/42/46) `B/fourroom_l2o_fixed2_fd2/far_c3_dc_qrl` |
| FourRoom far 3 doors | plain + HILP | 45.3 (48/42/46) `B/fourroom_l2o_fixed2_fd2/far_c3_dc_hilp` |
| FourRoom far 3 doors | plain + T2G | MISSING |
| FourRoom far 3 doors | plain + podreg | MISSING |
| FourRoom far 3 doors | plain + in-model (td1) | MISSING |
| FourRoom far 3 doors | both + QRL | MISSING |
| FourRoom far 3 doors | both + T2G | MISSING |
| Push-T | plain + CRL | MISSING |
| Push-T | plain + QRL | 48.0 (48/44/52) `T/pusht_l2o_fixed2_fd2/pusht_l2_seg_dc_qrl` |
| Push-T | plain + HILP | MISSING |
| Push-T | plain + T2G | 48.7 (46/54/46) `T/pusht_l2o_fixed2_fd2/pusht_l2_seg_dc_t2g` |
| Push-T | plain + podreg | MISSING |
| Push-T | plain + in-model (td1) | MISSING |
| Push-T | both + QRL | MISSING |
| Push-T | both + T2G | 39.3 (50/32/36) `T/pusht_l2o_fact_uni_resid_fd2/pusht_l2_seg_dc_t2g` |
| Cube | plain + CRL | MISSING |
| Cube | plain + QRL | 48.0 (38/50/56) `T/cube_l2o_fixed2_fd2/cube_l2_seg_dc_qrl` |
| Cube | plain + HILP | MISSING |
| Cube | plain + T2G | 44.7 (40/52/42) `T/cube_l2o_fixed2_fd2/cube_l2_seg_dc_t2g` |
| Cube | plain + podreg | MISSING |
| Cube | plain + in-model (td1) | MISSING |
| Cube | both + QRL | 59.3 (58/64/56) `T/cube_l2o_fact_uni_resid_fd2/cube_l2_seg_dc_qrl` |
| Cube | both + T2G | 60.7 (56/62/64) `T/cube_l2o_fact_uni_resid_fd2/cube_l2_seg_dc_t2g` |
| Scene | plain + CRL | MISSING |
| Scene | plain + QRL | MISSING |
| Scene | plain + HILP | MISSING |
| Scene | plain + T2G | MISSING |
| Scene | plain + podreg | MISSING |
| Scene | plain + in-model (td1) | MISSING |
| Scene | both + QRL | MISSING |
| Scene | both + T2G | MISSING |
| Reacher | plain + CRL | MISSING |
| Reacher | plain + QRL | MISSING |
| Reacher | plain + HILP | MISSING |
| Reacher | plain + T2G | MISSING |
| Reacher | plain + podreg | MISSING |
| Reacher | plain + in-model (td1) | MISSING |
| Reacher | both + QRL | MISSING |
| Reacher | both + T2G | MISSING |
