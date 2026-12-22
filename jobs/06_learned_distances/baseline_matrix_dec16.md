# Baseline matrix: every method in every environment (inventory, Dec 16 2026)

Read-only inventory. Nothing was submitted. Success is in percent, 50 tasks per planner seed, planner seeds 42/43/44.
Path prefixes: `T/` = /scratch/js16012/hjepa_home/results/, `B/` = /scratch/js16012/burst_results/ (each cell is `<run>/<eval>/p4{2,3,4}/metrics.yaml`).
Run names: AntMaze has no prefix (`l2o_*`); other environments are `<env>_l2o_*`. Training seed 42 = `<name>_fd2`, seeds 43/44 = `<name>_ts4{3,4}_fd2`.
The in-model distance (td1) is not a head: it is a retrained top level (`--tdist_weight 1.0`), run `<name>_td1_fd2`.
Working files for this inventory: /scratch/js16012/tmp/bypass/bm16/ (all_metrics.txt, rel.tsv, sacct.txt, build.py).

## 1. Matrix

Count for the learned-distance block (8 rows x 10 environment columns = 80 cells): 28 present, 3 queued, 2 incomplete, 47 missing.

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
| FourRoom normal | residual | INCOMPLETE: p44 = 100 (50 tasks); p42 97.9 on 48 tasks, p43 97.8 on 46 tasks, no metrics.yaml (`T/fourroom_l2o_fact_fixed2_resid_fd2/fourroom_l2_seg`; partial counts from `tdist/tdist_results_dec13.json`) | 43: 99.3 (98/100/100); 44: missing |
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
| AntMaze normal | plain + CRL | 72.7 (78/72/68) `B/l2o_fixed2_fd2/ant_l2_seg_dc_crl` (training seeds 43: 67.3, 44: 64.0) |
| AntMaze normal | plain + QRL | 82.7 (82/82/84) `B/l2o_fixed2_fd2/ant_l2_seg_dc_qrl` (Bursting head; training seeds 43: 76.7, 44: 86.7). Torch re-trained head: 85.3 (80/86/90) `T/l2o_fixed2_fd2/ant_l2_seg_dc_qrl` |
| AntMaze normal | plain + HILP | 76.0 (78/76/74) `B/l2o_fixed2_fd2/ant_l2_seg_dc_hilp` (training seeds 43: 77.3, 44: 72.0) |
| AntMaze normal | plain + T2G | 78.0 (68/86/80) `T/l2o_fixed2_fd2/ant_l2_seg_dc_t2g` |
| AntMaze normal | plain + podreg | 74.7 (72/80/72) `T/l2o_fixed2_fd2/ant_l2_seg_dc_podreg` |
| AntMaze normal | plain + in-model (td1) | 54.0 (56/42/64) `T/l2o_fixed2_td1_fd2/ant_l2_seg` |
| AntMaze normal | both + QRL | QUEUED 26736226 (t2g_e_both_qrl_ant). Head exists. Reduced-data heads already evaluated: f25 71.3 (64/80/70), f10 69.3 (68/66/74) in `T/l2o_fact_uni_resid_fd2/ant_l2_seg_dc_qrl_f{25,10}` |
| AntMaze normal | both + T2G | 68.7 (64/68/74) `T/l2o_fact_uni_resid_fd2/ant_l2_seg_dc_t2g` |
| AntMaze far 5 cells | plain + CRL | 40.0 (38/40/42) `B/l2o_fixed2_fd2/ant_l2_seg_d5_dc_crl` |
| AntMaze far 5 cells | plain + QRL | 68.7 (66/72/68) `B/l2o_fixed2_fd2/ant_l2_seg_d5_dc_qrl` |
| AntMaze far 5 cells | plain + HILP | 65.3 (64/66/66) `B/l2o_fixed2_fd2/ant_l2_seg_d5_dc_hilp` |
| AntMaze far 5 cells | plain + T2G | MISSING |
| AntMaze far 5 cells | plain + podreg | 26.7 (28/24/28) `T/l2o_fixed2_fd2/ant_l2_seg_d5_dc_podreg` |
| AntMaze far 5 cells | plain + in-model (td1) | 10.7 (12/8/12) `T/l2o_fixed2_td1_fd2/ant_l2_seg_d5` |
| AntMaze far 5 cells | both + QRL | QUEUED 26736319 (t2g_e_both_qrl_antd5). Head exists. Reduced-data heads: f25 68.7 (68/68/70), f10 59.3 (62/66/50) in `..._d5_dc_qrl_f{25,10}` |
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
| FourRoom normal | plain + in-model (td1) | INCOMPLETE and NOT queued: 95.7 on 23 tasks per planner seed (job 26597604 cancelled by root at 2 h 02; log shows it reached task 45). Model `fourroom_l2o_fixed2_td1_fd2` exists. |
| FourRoom normal | both + QRL | MISSING |
| FourRoom normal | both + T2G | MISSING |
| FourRoom far 3 doors | plain + CRL | 4.7 (4/6/4) `B/fourroom_l2o_fixed2_fd2/far_c3_dc_crl` |
| FourRoom far 3 doors | plain + QRL | 45.3 (48/42/46) `B/fourroom_l2o_fixed2_fd2/far_c3_dc_qrl` |
| FourRoom far 3 doors | plain + HILP | 45.3 (48/42/46) `B/fourroom_l2o_fixed2_fd2/far_c3_dc_hilp` |
| FourRoom far 3 doors | plain + T2G | MISSING |
| FourRoom far 3 doors | plain + podreg | MISSING |
| FourRoom far 3 doors | plain + in-model (td1) | INCOMPLETE and NOT queued: 2.1 on 16 tasks per planner seed (job 26597624 cancelled by root at 2 h 19). |
| FourRoom far 3 doors | both + QRL | MISSING |
| FourRoom far 3 doors | both + T2G | MISSING |
| Push-T | plain + CRL | MISSING |
| Push-T | plain + QRL | 48.0 (48/44/52) `T/pusht_l2o_fixed2_fd2/pusht_l2_seg_dc_qrl` |
| Push-T | plain + HILP | MISSING |
| Push-T | plain + T2G | 48.7 (46/54/46) `T/pusht_l2o_fixed2_fd2/pusht_l2_seg_dc_t2g` |
| Push-T | plain + podreg | MISSING |
| Push-T | plain + in-model (td1) | MISSING |
| Push-T | both + QRL | QUEUED 26763395 (t2g_e_both_qrl_pusht). Head exists. |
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

Notes on the tables.
1. FourRoom far for the four variants at seed 42 ran on CPU (`cpu_c3`); seeds 43/44 are Bursting `far_c3`. FourRoom far `both` at training seed 43 is missing.
2. FourRoom far QRL and HILP are equal at all three planner seeds; STATUS_bursting.md records that different episodes succeed (coincidence, checked there).
3. Scene `cpu` duplicates (CPU runs, 20-step goals): plain 45.3, length 48.0, residual 45.3, both 44.7. Reacher has six evals per model on Bursting (normal/hard x o25/o50/o100); o50 is shown.
4. AntMaze 9 cells exists for plain (0.0) and both (1.3) only: `B/l2o_{fixed2,fact_uni_resid}_fd2/ant_l2_seg_c9_burst`.
5. The Bursting "top x bottom grid" numbers in STATUS_bursting.md (for example FourRoom plain 52.7) come from different twins (`*_lw_fd2`, `*_ls_fd2`) and are not used here.
6. Push-T and Cube plain + QRL use the heads in `hjepa_home/distheads_llqrl/{pusht,cube}_l2o_fixed2/qrl/`.

## 2. What each missing cell needs

Assets present on Torch (training seed 42):
| asset | AntMaze | FourRoom | Push-T | Cube | Scene | Reacher |
|---|---|---|---|---|---|---|
| world models, 4 variants + `_fd2` twins (`hjepa_home/ckpts/<env>/`) | yes | yes | yes | yes | yes | NO (on Bursting only; Torch has only `lewm_release`, `smoke_reacher`) |
| td1 models (4 variants + twins) | yes | yes | no | no | no | no |
| level-1 cache (`l3cache/*l1_{train,val}.pt`) | yes | yes | yes | yes | yes (`scene_l1_*`) | no |
| level-2 latent cache, plain | `dist_ant_s42_l2z_*`, `t2g_l2o_fixed2_l2z_*` | `dist_fourroom_s42_l2z_*`, `t2g_fourroom_l2o_fixed2_l2z_*` | `t2g_pusht_l2o_fixed2_l2z_*`, `llqrl_pusht_*` | `t2g_cube_l2o_fixed2_l2z_*`, `llqrl_cube_*` | no | no |
| level-2 latent cache, both | `t2g_l2o_fact_uni_resid_l2z_*` | yes | yes | yes | no | no |
| CRL head, plain | Bursting only (not copied) | Bursting only | no | no | no | no |
| HILP head, plain | Bursting only | Bursting only | no | no | no | no |
| QRL head, plain | `distheads/ant/s42/qrl`, `burst_results/distheads/ant/s42/qrl` | `burst_results/distheads/fourroom/s42/qrl` | `distheads_llqrl/pusht_l2o_fixed2/qrl` | `distheads_llqrl/cube_l2o_fixed2/qrl` | no | no |
| T2G head, plain | `distheads_t2g/l2o_fixed2/t2g` | `distheads_t2g/fourroom_l2o_fixed2/t2g` | yes | yes | no | no |
| podreg head, plain | `distheads/ant/s42/podreg` | `distheads/fourroom/s42/podreg` | no | no | no | no |
| QRL and T2G heads, both | `distheads_t2g/l2o_fact_uni_resid/{qrl,t2g}` | `distheads_t2g/fourroom_l2o_fact_uni_resid/{qrl,t2g}` | yes | yes | no | no |
| dataset | yes | yes | yes | yes | `visual_scene_play_*.h5` | `reacher_{train,val}.h5` |

Past durations (sacct, one GPU, three planner seeds packed in one job unless stated):
- AntMaze normal eval: 1.8 to 2.5 h. AntMaze 5 cells: 3.0 to 3.9 h. AntMaze 6 cells: 4.4 h (one job). 7 cells: no record, assume 4.5 h.
- FourRoom normal eval: 1.9 to 2.2 h. FourRoom far: one planner seed took 1.6 h on a model that succeeds (82%); a failing model reached 16 of 50 tasks in 2.3 h. Assume 3 to 7 h.
- Push-T eval: 0.6 h. Cube eval: 0.15 h. Scene eval: 0.1 h (80-step goals 0.45 h). Reacher eval: no Torch record.
- Head training: T2G 0.27 h for 8 heads; QRL 2.65 h for 4 heads in one job; podreg + podsig + QRL for 2 environments 3.2 h; Bursting: CRL 3.1 h, QRL/HILP 5.4 h (packed, 3e5 steps).
- td1 training: AntMaze 4.3 h, FourRoom 1.9 h (4 variants packed per job). Twins: 3 min CPU. Level-2 cache: about 0.2 h GPU.

RISK, not resolved: 16 FourRoom GPU jobs on Torch were "CANCELLED by 0" (root) after 2 h 01 to 2 h 27 of run time (td1, T2G, QRL, podreg, rlb evals), while AntMaze jobs of 3 to 4 h on the same partitions finished. The cause is not determined. FourRoom jobs that finish under 2 h (1 h 52 to 2 h 13) survive. The pack script skips only planner seeds that have metrics.yaml; whether it resumes inside a seed was not checked. Options: one planner seed per job, or the CPU route used for `cpu_c3`.

Per cell:
| cells | head | model | cache | work | GPU-h |
|---|---|---|---|---|---|
| AntMaze normal / 5 cells / Push-T: both + QRL | yes | yes | yes | queued 26736226, 26736319, 26763395 | about 6.5 (already queued) |
| AntMaze 5 cells: plain + T2G, both + T2G | yes | yes | yes | 2 evals | 7 |
| FourRoom normal: plain + T2G, plain + podreg, both + QRL, both + T2G | yes | yes | yes | 4 evals (all were cancelled by root once or twice; none is queued) | 8.5 |
| FourRoom normal: plain td1; residual seed 42 (p42, p43) | - | yes | - | 2 evals to finish | 3 |
| FourRoom far: plain + T2G, plain + podreg, both + QRL, both + T2G, plain td1 | yes | yes | yes | 5 evals | 15 to 35 |
| Push-T and Cube: plain + CRL, HILP, podreg | NO | yes | yes | train 6 heads (2 jobs, 3 per GPU), 6 evals in 2 packed jobs | 11 + 2.5 |
| Push-T and Cube: plain td1 | - | NO | level-1 cache yes | train 2 models (1 job each or one packed), twins on CPU, 2 evals | 4 + 1 |
| Cube: both + QRL | present | | | - | 0 |
| Scene: all 8 rows | NO | yes (td1: NO) | NO | build 2 caches, train 7 heads (CRL, QRL, HILP, T2G, podreg on plain; QRL, T2G on both), train 1 td1 model, 8 evals in one job | 0.4 + 11 + 2 + 1 |
| Reacher: all 8 rows | NO | NO on Torch | NO | first copy the 4 Reacher models and the level-1 model from Bursting (no GPU; Bursting budget is CV 292/297 h, DL 274/280 h, so do not train there), then the Scene recipe | about 16, eval time unknown |
| AntMaze 7 cells: CRL, HILP, T2G, podreg, td1, both + QRL, both + T2G | CRL/HILP on Bursting only (copy, or retrain 1 job about 5.4 h from `dist_ant_s42_l2z`) | yes | yes | 7 evals | about 31 (+5.4) |
| AntMaze 6 cells: length, residual, CRL, HILP, T2G, podreg, td1, both + T2G | same | yes | yes | 8 evals | about 35 |

Queued jobs that do not fill a matrix cell: te_fourroom_*_td1 26774784, 26774861, 26774968 (td1 on length/residual/both, not plain); t2g_cov_* 26775049, 26788088, 26788139, 26788185 (QRL trained on 25% / 100% data fractions); rlb_* 26853667/8 running and 26854487-94 (residual lower level, Push-T and Cube).

## 3. DROID (offline)

What exists.
1. Ranking metrics per head, validation episodes, head training seed 42 only, 50k steps, six input views (pca16, pca64, full 384-d, hist4, nuis1536, l2). Source: `cd /scratch/js16012/baselines/distance_droid && python code/aggregate.py runs/main` (needs numpy; ran with /scratch/js16012/envs/hjepa/bin/python). Heads: latent L2 (no training), QRL, CRL, T2G, podreg, podsig.
   View `l2` (384-d), goal-anchored Spearman at windows 1-8 / 9-32 / 33-128 / all, then cross-episode AUC long:
   | head | 1-8 | 9-32 | 33-128 | all | xAUC long |
   |---|---|---|---|---|---|
   | latent L2 | 0.816 | 0.445 | 0.307 | 0.552 | 0.960 |
   | QRL | 0.565 | 0.251 | 0.137 | 0.352 | 0.984 |
   | CRL | 0.381 | 0.250 | 0.148 | 0.371 | 0.999 |
   | T2G | 0.811 | 0.464 | 0.277 | 0.541 | 0.901 |
   | podreg | 0.693 | 0.416 | 0.374 | 0.601 | 0.699 |
   | podsig | 0.453 | 0.202 | 0.096 | 0.317 | 0.967 |
   The other five views are in the aggregate output; podreg has the best long-window anchored rank in every view, CRL the best cross-episode AUC.
2. A planning metric exists, but not success and not with any learned head: open-loop action end distance (lower is better), 16 clips x planner seeds 1-3, `hjepa_home/results/droid/<model>_fd3/droid_l2/p{1,2,3}/eval.csv` (`ate/end_distance` and its xyz / orientation / closure parts). Table from /scratch/js16012/tmp/bypass/droid_seeds_table_26639790.out:
   | method | model | seed 42 | 43 | 44 | mean |
   |---|---|---|---|---|---|
   | plain | droid_l2o_fixed3_idm | 3.005 | 3.163 | 2.795 | 2.988 |
   | length | droid_l2o_rand_uni_idm | 2.909 | 2.928 | 2.928 | 2.922 |
   | residual | droid_l2o_fact_fixed3_resid_idm | queued | queued | queued | - |
   | both | droid_l2o_fact_uni_resid_idm | 2.829 | 2.826 | 2.996 | 2.884 |
3. The queued pe_droid_* jobs (script /scratch/js16012/tmp/bypass/pack_droid_eval.sbatch) measure exactly this end distance: 26639691 = residual at training seeds 42-44 (fills the empty row); 26639693 / 26639695 / 26639697 / 26639699 = residual / plain / length / both at training seeds 45-47. Their training jobs (pk_droid_*) completed. 3 h limit each.

What is missing per method.
- plain, length, both: end distance present (3 training seeds); seeds 45-47 queued.
- residual: end distance queued (26639691).
- plain + CRL / QRL / T2G / podreg: ranking metrics only. No head was ever used as the planner cost in DROID; that needs the DISTCOST hook on the DROID eval path (not checked that it works there) plus heads trained on the planner's own level-2 latents.
- plain + HILP: no DROID head at all (not in runs/main).
- in-model distance (td1): no DROID td1 model.
- both + QRL, both + T2G: nothing.
- Success rate: cannot exist (offline data, no simulator).

## 4. Recommended minimal submission (training seed 42, planner seeds 42/43/44; not submitted)

Keep the 3 queued both + QRL jobs and the 5 queued pe_droid jobs.
| tier | content | new GPU jobs | GPU-h |
|---|---|---|---|
| 1 | evals only, heads exist: AntMaze 5 cells T2G x2; FourRoom normal x6 (T2G, podreg, both + QRL, both + T2G, plain td1, residual finish); FourRoom far x5 | 13 | about 40 (FourRoom far is the uncertain part: 15 to 35) |
| 2 | Push-T + Cube: CRL, HILP, podreg heads (2 jobs), plain td1 models (2 jobs), packed evals (2 jobs) | 6 | about 18 |
| 3 | Scene: caches (1), heads (2), td1 (1), packed evals (1) | 5 | about 14 |
| total, tiers 1-3 | | 24 | about 72 |
| 4 (blocked) | Reacher: copy models from Bursting first, then as Scene | 5 | about 16, eval time unknown |
| 5 (optional) | AntMaze 7 cells row (7 evals + CRL/HILP head copy or 1 retrain) | 7 to 8 | 31 to 37 |
| 5b (optional) | AntMaze 6 cells row | 8 | about 35 |
After tiers 1-3 the matrix is complete for AntMaze normal / 5 cells, FourRoom, Push-T, Cube, Scene (the 21 distance cells of AntMaze 6 cells, AntMaze 7 cells and Reacher stay open).
Before submitting: decide the FourRoom root-cancellation question, run the CPU smoke test for each new head kind per environment, and confirm the queue size.

## Filled Dec 17 2026 (bm16 jobs; state at 09:50, queue paused by the author for GPU slots)

Appended; nothing above was changed. Training seed 42. Planner seeds 42/43/44. 50 tasks. T = /scratch/js16012/hjepa_home/results/. Scripts, job list and logs: /scratch/js16012/tmp/bypass/bm16/ (jobs.txt, logs/, fill_table.py). Live table: /scratch/js16012/tmp/bypass/bm16/MATRIX_status.md. Scene paths: /scratch/js16012/tmp/bypass/bm16/SCENE_PATHS.md.

Settings, as the existing cells of each row (checked in the "EVAL" lines of the logs):
- T2G rows: the head replaces the model cost (DISTCOST_ONLY=1, DISTCOST_POW=1, weight 1), library baselines/distance_t2g/heads.py. T2G clip 24 for AntMaze and FourRoom, 16 for Push-T, Cube and Scene (Scene clip is my choice, as the other manipulation tasks).
- CRL, QRL, HILP on the plain model: added to the model cost (weight 1, power 2), snapshot library distance_snap_dec13/burst_dist/code/heads.py. 300,000 steps, batch 1024.
- podreg on the plain model: added (weight 1, power 2), library baselines/distance/heads.py. 300,000 steps.
- QRL on the both model: added (weight 1, power 2, DISTCOST_ONLY=0), head in distheads_t2g/<model>/qrl, library baselines/distance_t2g/heads.py.
- td1: plain top-level training arguments plus --tdist_weight 1.0, then the forced-duration-2 twin. No head.
- All new heads use the training split only, with hindsight-relabelled goals as the existing heads. No evaluation trajectory was used for training.
- FourRoom ran one planner seed per job under a 1 h 55 limit with chunk resume. The other environments ran three planner seeds on one GPU.
- Scene long goals: scene_l2_seg planner, task files eval_trajs/scene/goal_offset_{160,240}_val.pt (validation episodes, generator seed 42), step budget = 1.5 x offset (240 and 360), as 20 -> 30 and 80 -> 120.

Not finished at this time (jobs held or to resubmit; see MATRIX_status.md): FourRoom far plain + T2G (one seed at 29 tasks, two not started), FourRoom far both + T2G (third seed at 48 of 50 tasks), Scene 240-step rows with heads (paused at the floor), every new AntMaze 6-cell and 7-cell cell, the AntMaze CRL/HILP heads on Torch, the dimension-axis test on simulator latents.

Scene composition (object subtasks that differ between start and goal, privileged state, OGBench thresholds): 20 steps mean 1.10; 80 steps mean 1.82; 160 steps mean 2.46; 240 steps mean 2.92. Flatness of the plain model's level-2 distance: 0.63 of the plateau at 160 steps, 0.73 at 240, 0.90 at about 500. The long-goal set is therefore not in the flat regime (see the addendum in scene_dimension_prediction_dec16.md).

### Tier 1

| environment | row | mean (planner 42/43/44) and path |
|---|---|---|
| AntMaze far 5 cells | plain + T2G | 68.7 (70/60/76) `T/l2o_fixed2_fd2/ant_l2_seg_d5_dc_t2g` |
| AntMaze far 5 cells | both + T2G | 59.3 (60/62/56) `T/l2o_fact_uni_resid_fd2/ant_l2_seg_d5_dc_t2g` |
| FourRoom normal | residual (four-variant row) | 98.7 (98/98/100) `T/fourroom_l2o_fact_fixed2_resid_fd2/fourroom_l2_seg` |
| FourRoom normal | plain + T2G | 100.0 (100/100/100) `T/fourroom_l2o_fixed2_fd2/fourroom_l2_seg_dc_t2g` |
| FourRoom normal | plain + podreg | 100.0 (100/100/100) `T/fourroom_l2o_fixed2_fd2/fourroom_l2_seg_dc_podreg` |
| FourRoom normal | plain + in-model (td1) | 93.3 (92/90/98) `T/fourroom_l2o_fixed2_td1_fd2/fourroom_l2_seg` |
| FourRoom normal | both + QRL | 100.0 (100/100/100) `T/fourroom_l2o_fact_uni_resid_fd2/fourroom_l2_seg_dc_qrl` |
| FourRoom normal | both + T2G | 100.0 (100/100/100) `T/fourroom_l2o_fact_uni_resid_fd2/fourroom_l2_seg_dc_t2g` |
| FourRoom far 3 doors | plain + T2G | INCOMPLETE [13/29 tasks] [0/0 tasks] [0/0 tasks] `T/fourroom_l2o_fixed2_fd2/far_c3_dc_t2g` |
| FourRoom far 3 doors | plain + podreg | 18.0 (16/18/20) `T/fourroom_l2o_fixed2_fd2/far_c3_dc_podreg` |
| FourRoom far 3 doors | plain + in-model (td1) | 4.0 (4/2/6) `T/fourroom_l2o_fixed2_td1_fd2/gpu_c3` |
| FourRoom far 3 doors | both + QRL | 62.7 (58/58/72) `T/fourroom_l2o_fact_uni_resid_fd2/far_c3_dc_qrl` |
| FourRoom far 3 doors | both + T2G | INCOMPLETE 100 100 [47/48 tasks] `T/fourroom_l2o_fact_uni_resid_fd2/far_c3_dc_t2g` |

### Tier 2

| environment | row | mean (planner 42/43/44) and path |
|---|---|---|
| Push-T | plain + CRL | 30.0 (22/40/28) `T/pusht_l2o_fixed2_fd2/pusht_l2_seg_dc_crl` |
| Push-T | plain + HILP | 52.7 (56/52/50) `T/pusht_l2o_fixed2_fd2/pusht_l2_seg_dc_hilp` |
| Push-T | plain + podreg | 43.3 (46/48/36) `T/pusht_l2o_fixed2_fd2/pusht_l2_seg_dc_podreg` |
| Push-T | plain + in-model (td1) | 40.0 (44/38/38) `T/pusht_l2o_fixed2_td1_fd2/pusht_l2_seg` |
| Cube | plain + CRL | 27.3 (20/32/30) `T/cube_l2o_fixed2_fd2/cube_l2_seg_dc_crl` |
| Cube | plain + HILP | 46.7 (42/46/52) `T/cube_l2o_fixed2_fd2/cube_l2_seg_dc_hilp` |
| Cube | plain + podreg | 32.0 (30/34/32) `T/cube_l2o_fixed2_fd2/cube_l2_seg_dc_podreg` |
| Cube | plain + in-model (td1) | 42.7 (40/44/44) `T/cube_l2o_fixed2_td1_fd2/cube_l2_seg` |

### Tier 3: Scene (20-step goals)

| environment | row | mean (planner 42/43/44) and path |
|---|---|---|
| Scene (20-step goals) | plain | 49.3 (48/52/48) `T/scene_l2o_fixed2_fd2/scene_l2_seg` |
| Scene (20-step goals) | length | 40.7 (36/42/44) `T/scene_l2o_rand_uni_fd2/scene_l2_seg` |
| Scene (20-step goals) | residual | 42.0 (36/42/48) `T/scene_l2o_fact_fixed2_resid_fd2/scene_l2_seg` |
| Scene (20-step goals) | both | 46.7 (38/46/56) `T/scene_l2o_fact_uni_resid_fd2/scene_l2_seg` |
| Scene (20-step goals) | plain + CRL | 44.0 (40/46/46) `T/scene_l2o_fixed2_fd2/scene_l2_seg_dc_crl` |
| Scene (20-step goals) | plain + QRL | 44.7 (42/50/42) `T/scene_l2o_fixed2_fd2/scene_l2_seg_dc_qrl` |
| Scene (20-step goals) | plain + HILP | 47.3 (48/46/48) `T/scene_l2o_fixed2_fd2/scene_l2_seg_dc_hilp` |
| Scene (20-step goals) | plain + T2G | 42.7 (48/42/38) `T/scene_l2o_fixed2_fd2/scene_l2_seg_dc_t2g` |
| Scene (20-step goals) | plain + podreg | 44.7 (46/44/44) `T/scene_l2o_fixed2_fd2/scene_l2_seg_dc_podreg` |
| Scene (20-step goals) | plain + in-model (td1) | 44.7 (46/48/40) `T/scene_l2o_fixed2_td1_fd2/scene_l2_seg` |
| Scene (20-step goals) | both + QRL | 48.7 (46/56/44) `T/scene_l2o_fact_uni_resid_fd2/scene_l2_seg_dc_qrl` |
| Scene (20-step goals) | both + T2G | 43.3 (42/40/48) `T/scene_l2o_fact_uni_resid_fd2/scene_l2_seg_dc_t2g` |

### Tier 3: Scene (80-step goals)

| environment | row | mean (planner 42/43/44) and path |
|---|---|---|
| Scene (80-step goals) | plain | 11.3 (12/14/8) `T/scene_l2o_fixed2_fd2/scene_l2_seg_o80` |
| Scene (80-step goals) | length | 12.0 (10/12/14) `T/scene_l2o_rand_uni_fd2/scene_l2_seg_o80` |
| Scene (80-step goals) | residual | 15.3 (14/14/18) `T/scene_l2o_fact_fixed2_resid_fd2/scene_l2_seg_o80` |
| Scene (80-step goals) | both | 15.3 (16/14/16) `T/scene_l2o_fact_uni_resid_fd2/scene_l2_seg_o80` |
| Scene (80-step goals) | plain + CRL | 11.3 (12/12/10) `T/scene_l2o_fixed2_fd2/scene_l2_seg_o80_dc_crl` |
| Scene (80-step goals) | plain + QRL | 16.0 (12/18/18) `T/scene_l2o_fixed2_fd2/scene_l2_seg_o80_dc_qrl` |
| Scene (80-step goals) | plain + HILP | 11.3 (8/14/12) `T/scene_l2o_fixed2_fd2/scene_l2_seg_o80_dc_hilp` |
| Scene (80-step goals) | plain + T2G | 12.7 (10/14/14) `T/scene_l2o_fixed2_fd2/scene_l2_seg_o80_dc_t2g` |
| Scene (80-step goals) | plain + podreg | 14.0 (14/14/14) `T/scene_l2o_fixed2_fd2/scene_l2_seg_o80_dc_podreg` |
| Scene (80-step goals) | plain + in-model (td1) | 14.0 (10/16/16) `T/scene_l2o_fixed2_td1_fd2/scene_l2_seg_o80` |
| Scene (80-step goals) | both + QRL | 14.0 (16/18/8) `T/scene_l2o_fact_uni_resid_fd2/scene_l2_seg_o80_dc_qrl` |
| Scene (80-step goals) | both + T2G | 16.7 (20/12/18) `T/scene_l2o_fact_uni_resid_fd2/scene_l2_seg_o80_dc_t2g` |

### Both + QRL cells moved from the low-priority account

| environment | row | mean (planner 42/43/44) and path |
|---|---|---|
| AntMaze normal | both + QRL | 77.3 (76/84/72) `T/l2o_fact_uni_resid_fd2/ant_l2_seg_dc_qrl` |
| AntMaze far 5 cells | both + QRL | 56.7 (52/52/66) `T/l2o_fact_uni_resid_fd2/ant_l2_seg_d5_dc_qrl` |
| Push-T | both + QRL | 36.0 (38/38/32) `T/pusht_l2o_fact_uni_resid_fd2/pusht_l2_seg_dc_qrl` |

### Scene long goals: Scene (160-step goals)

| environment | row | mean (planner 42/43/44) and path |
|---|---|---|
| Scene (160-step goals) | plain | 2.7 (4/2/2) `T/scene_l2o_fixed2_fd2/scene_l2_seg_o160` |
| Scene (160-step goals) | length | 7.3 (8/10/4) `T/scene_l2o_rand_uni_fd2/scene_l2_seg_o160` |
| Scene (160-step goals) | residual | 5.3 (6/0/10) `T/scene_l2o_fact_fixed2_resid_fd2/scene_l2_seg_o160` |
| Scene (160-step goals) | both | 7.3 (8/8/6) `T/scene_l2o_fact_uni_resid_fd2/scene_l2_seg_o160` |
| Scene (160-step goals) | plain + CRL | 6.0 (6/4/8) `T/scene_l2o_fixed2_fd2/scene_l2_seg_o160_dc_crl` |
| Scene (160-step goals) | plain + QRL | 4.0 (2/4/6) `T/scene_l2o_fixed2_fd2/scene_l2_seg_o160_dc_qrl` |
| Scene (160-step goals) | plain + HILP | 6.7 (4/8/8) `T/scene_l2o_fixed2_fd2/scene_l2_seg_o160_dc_hilp` |
| Scene (160-step goals) | plain + T2G | 2.7 (0/4/4) `T/scene_l2o_fixed2_fd2/scene_l2_seg_o160_dc_t2g` |
| Scene (160-step goals) | plain + podreg | 3.3 (2/2/6) `T/scene_l2o_fixed2_fd2/scene_l2_seg_o160_dc_podreg` |
| Scene (160-step goals) | both + QRL | 6.7 (10/4/6) `T/scene_l2o_fact_uni_resid_fd2/scene_l2_seg_o160_dc_qrl` |
| Scene (160-step goals) | both + T2G | 6.0 (8/6/4) `T/scene_l2o_fact_uni_resid_fd2/scene_l2_seg_o160_dc_t2g` |

### Scene long goals: Scene (240-step goals)

| environment | row | mean (planner 42/43/44) and path |
|---|---|---|
| Scene (240-step goals) | plain | 0.0 (0/0/0) `T/scene_l2o_fixed2_fd2/scene_l2_seg_o240` |
| Scene (240-step goals) | length | 2.0 (4/2/0) `T/scene_l2o_rand_uni_fd2/scene_l2_seg_o240` |
| Scene (240-step goals) | residual | 0.7 (0/2/0) `T/scene_l2o_fact_fixed2_resid_fd2/scene_l2_seg_o240` |
| Scene (240-step goals) | both | 1.3 (2/2/0) `T/scene_l2o_fact_uni_resid_fd2/scene_l2_seg_o240` |
| Scene (240-step goals) | plain + CRL | NOT RUN YET `T/scene_l2o_fixed2_fd2/scene_l2_seg_o240_dc_crl` |
| Scene (240-step goals) | plain + QRL | INCOMPLETE [0/16 tasks] [0/17 tasks] [0/16 tasks] `T/scene_l2o_fixed2_fd2/scene_l2_seg_o240_dc_qrl` |
| Scene (240-step goals) | plain + HILP | NOT RUN YET `T/scene_l2o_fixed2_fd2/scene_l2_seg_o240_dc_hilp` |
| Scene (240-step goals) | plain + T2G | NOT RUN YET `T/scene_l2o_fixed2_fd2/scene_l2_seg_o240_dc_t2g` |
| Scene (240-step goals) | plain + podreg | NOT RUN YET `T/scene_l2o_fixed2_fd2/scene_l2_seg_o240_dc_podreg` |
| Scene (240-step goals) | both + QRL | NOT RUN YET `T/scene_l2o_fact_uni_resid_fd2/scene_l2_seg_o240_dc_qrl` |
| Scene (240-step goals) | both + T2G | NOT RUN YET `T/scene_l2o_fact_uni_resid_fd2/scene_l2_seg_o240_dc_t2g` |

### AntMaze beyond 5 cells: AntMaze 6 cells

| environment | row | mean (planner 42/43/44) and path |
|---|---|---|
| AntMaze 6 cells | plain | NOT RUN YET `T/l2o_fixed2_fd2/ant_l2_seg_c6` |
| AntMaze 6 cells | length | NOT RUN YET `T/l2o_rand_uni_fd2/ant_l2_seg_c6` |
| AntMaze 6 cells | residual | INCOMPLETE [1/16 tasks] [0/16 tasks] [0/16 tasks] `T/l2o_fact_fixed2_resid_fd2/ant_l2_seg_c6` |
| AntMaze 6 cells | both | NOT RUN YET `T/l2o_fact_uni_resid_fd2/ant_l2_seg_c6` |
| AntMaze 6 cells | plain + CRL | NOT RUN YET `T/l2o_fixed2_fd2/ant_l2_seg_c6_dc_crl` |
| AntMaze 6 cells | plain + QRL | 58.7 (54/60/62) `T/l2o_fixed2_fd2/ant_l2_seg_c6_dc_qrl` |
| AntMaze 6 cells | plain + HILP | NOT RUN YET `T/l2o_fixed2_fd2/ant_l2_seg_c6_dc_hilp` |
| AntMaze 6 cells | plain + T2G | NOT RUN YET `T/l2o_fixed2_fd2/ant_l2_seg_c6_dc_t2g` |
| AntMaze 6 cells | plain + podreg | NOT RUN YET `T/l2o_fixed2_fd2/ant_l2_seg_c6_dc_podreg` |
| AntMaze 6 cells | plain + in-model (td1) | INCOMPLETE [0/17 tasks] [1/17 tasks] [1/17 tasks] `T/l2o_fixed2_td1_fd2/ant_l2_seg_c6` |
| AntMaze 6 cells | both + QRL | 48.0 (56/36/52) `T/l2o_fact_uni_resid_fd2/ant_l2_seg_c6_dc_qrl` |
| AntMaze 6 cells | both + T2G | NOT RUN YET `T/l2o_fact_uni_resid_fd2/ant_l2_seg_c6_dc_t2g` |

### AntMaze beyond 5 cells: AntMaze 7 cells

| environment | row | mean (planner 42/43/44) and path |
|---|---|---|
| AntMaze 7 cells | plain | 4.7 (2/4/8) `T/l2o_fixed2_fd2/ant_l2_seg_d7` |
| AntMaze 7 cells | length | 0.0 (0/0/0) `T/l2o_rand_uni_fd2/ant_l2_seg_d7` |
| AntMaze 7 cells | residual | 0.0 (0/0/0) `T/l2o_fact_fixed2_resid_fd2/ant_l2_seg_d7` |
| AntMaze 7 cells | both | 5.3 (4/4/8) `T/l2o_fact_uni_resid_fd2/ant_l2_seg_d7` |
| AntMaze 7 cells | plain + CRL | NOT RUN YET `T/l2o_fixed2_fd2/ant_l2_seg_d7_dc_crl` |
| AntMaze 7 cells | plain + QRL | 72.7 (72/70/76) `T/l2o_fixed2_fd2/ant_l2_seg_d7_dc_qrl` |
| AntMaze 7 cells | plain + HILP | NOT RUN YET `T/l2o_fixed2_fd2/ant_l2_seg_d7_dc_hilp` |
| AntMaze 7 cells | plain + T2G | NOT RUN YET `T/l2o_fixed2_fd2/ant_l2_seg_d7_dc_t2g` |
| AntMaze 7 cells | plain + podreg | NOT RUN YET `T/l2o_fixed2_fd2/ant_l2_seg_d7_dc_podreg` |
| AntMaze 7 cells | plain + in-model (td1) | NOT RUN YET `T/l2o_fixed2_td1_fd2/ant_l2_seg_d7` |
| AntMaze 7 cells | both + QRL | NOT RUN YET `T/l2o_fact_uni_resid_fd2/ant_l2_seg_d7_dc_qrl` |
| AntMaze 7 cells | both + T2G | NOT RUN YET `T/l2o_fact_uni_resid_fd2/ant_l2_seg_d7_dc_t2g` |

### Filled Dec 17 2026, later (jobs bm16_fr2_*, 26929866-26929871): FourRoom far (3 doors) rows finished

| environment | row | mean (planner 42/43/44) and path |
|---|---|---|
| FourRoom far 3 doors | plain + T2G | 39.3 (40/40/38) `T/fourroom_l2o_fixed2_fd2/far_c3_dc_t2g` |
| FourRoom far 3 doors | both + T2G | 99.3 (100/100/98) `T/fourroom_l2o_fact_uni_resid_fd2/far_c3_dc_t2g` |
