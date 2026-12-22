# FULL matrix: residual + length loss + stitched positives (sp_exp_q50)

Updated 2026-12-18 05:24. Training seed 42; planner seeds 42/43/44; 50 tasks; success %. Rule: stitchpos_prediction_dec16.md, Addendum 8.
Paired test = FULL minus the row, bootstrap over tasks (95% interval). Baseline cells (a), (b), (d) belong to the matrix agent (bm16) unless stated.
All heads (ours and QRL) use hindsight-relabelled goals from the training split. One training seed.
FourRoom far: the no-head rows (a) and plain are CPU runs of the same far_c3 task (result tag cpu_c3; eval config equal to ours except device). The stitched head is in added mode only (weight 1, POW 2).

| cell | method | per seed | mean | FULL minus row [95%] | verdict for FULL | job | status |
|---|---|---|---|---|---|---|---|
| AntMaze normal | FULL: both + sp_exp_q50 | 78/80/68 | 75.3 |  |  | 26911801 | done |
| AntMaze normal | (a) both, no head | 80/66/72 | 72.7 | +2.7 [-5.3, +11.3] | within spread | - | done |
| AntMaze normal | (b) both + QRL | 76/84/72 | 77.3 | -2.0 [-12.7, +8.7] | within spread | - | done |
| AntMaze normal | (c) plain + sp_exp_q50 | 84/76/78 | 79.3 | -4.0 [-14.7, +6.0] | within spread | - | done |
| AntMaze normal | (d) plain + QRL | 80/86/90 | 85.3 | -10.0 [-18.7, -1.3] | beaten | - | done |
| AntMaze normal | plain, no head | 50/38/38 | 42.0 | +33.3 [+21.3, +46.0] | beats | - | done |
| AntMaze 5 cells | FULL: both + sp_exp_q50 | 52/44/38 | 44.7 |  |  | 26911800 | done |
| AntMaze 5 cells | (a) both, no head | 32/30/24 | 28.7 | +16.0 [+3.3, +28.0] | beats | - | done |
| AntMaze 5 cells | (b) both + QRL | 52/52/66 | 56.7 | -12.0 [-22.7, -1.3] | beaten | - | done |
| AntMaze 5 cells | (c) plain + sp_exp_q50 | 56/66/62 | 61.3 | -16.7 [-28.0, -5.3] | beaten | - | done |
| AntMaze 5 cells | (d) plain + QRL | 64/68/68 | 66.7 | -22.0 [-32.7, -10.7] | beaten | 26904580 | done |
| AntMaze 5 cells | plain, no head | 8/10/8 | 8.7 | +36.0 [+26.7, +45.3] | beats | - | done |
| Cube | FULL: both + sp_exp_q50 | 56/56/58 | 56.7 |  |  | 26974671 | done |
| Cube | (a) both, no head | 62/58/72 | 64.0 | -7.3 [-18.0, +3.3] | within spread | - | done |
| Cube | (b) both + QRL | 58/64/56 | 59.3 | -2.7 [-14.0, +8.7] | within spread | - | done |
| Cube | (c) plain + sp_exp_q50 | 40/36/38 | 38.0 | +18.7 [+7.3, +30.0] | beats | 26944616,26952426 | done |
| Cube | (d) plain + QRL | 38/50/56 | 48.0 | +8.7 [-0.7, +17.3] | within spread | - | done |
| Cube | plain, no head | 40/48/46 | 44.7 | +12.0 [+1.3, +22.7] | beats | - | done |
| Push-T | FULL: both + sp_exp_q50 | 38/44/34 | 38.7 |  |  | 26909019 | done |
| Push-T | (a) both, no head | 44/42/44 | 43.3 | -4.7 [-15.3, +5.3] | within spread | - | done |
| Push-T | (b) both + QRL | 38/38/32 | 36.0 | +2.7 [-6.0, +11.3] | within spread | - | done |
| Push-T | (c) plain + sp_exp_q50 | -/-/- | - |  |  | - | pending (feeder: waits for its head or a slot) |
| Push-T | (d) plain + QRL | 48/44/52 | 48.0 | -9.3 [-19.3, +0.7] | within spread | - | done |
| Push-T | plain, no head | 44/32/36 | 37.3 | +1.3 [-8.0, +10.7] | within spread | - | done |
| FourRoom far (3 doors) | FULL: both + sp_exp_q50 | 84/88/- | 86.0 (2 seeds) |  |  | 26961966,26973617,26973968,26962040,26973618,26973983,26962047,26973623,26997648 | running, 2/3 seeds done |
| FourRoom far (3 doors) | (a) both, no head | 74/60/70 | 68.0 |  |  | - | done |
| FourRoom far (3 doors) | (b) both + QRL | 58/58/72 | 62.7 |  |  | - | done |
| FourRoom far (3 doors) | (c) plain + sp_exp_q50 | 26/22/- | 24.0 (2 seeds) |  |  | 26949555,26952455,26949561,26953021,26949570,26952618,26953031,26962265,26962472 | pending (queued), 2/3 seeds done |
| FourRoom far (3 doors) | (d) plain + QRL | -/-/- | - |  |  | - | pending (bm16/existing) |
| FourRoom far (3 doors) | plain, no head | 2/2/0 | 1.3 |  |  | - | done |
| FourRoom far (3 doors) | both + QRL, replace mode (bm16 far_c3_dc_qrl_rp1) | 100/100/100 | 100.0 |  |  | - | done |
| FourRoom far (3 doors) | both + T2G, replace mode (bm16 far_c3_dc_t2g) | 100/100/98 | 99.3 |  |  | - | done |
| FourRoom normal | FULL: both + sp_exp_q50 | -/-/- | - |  |  | - | pending (feeder: waits for its head or a slot) |
| FourRoom normal | (a) both, no head | 100/100/100 | 100.0 |  |  | - | done |
| FourRoom normal | (b) both + QRL | 100/100/100 | 100.0 |  |  | - | done |
| FourRoom normal | (c) plain + sp_exp_q50 | -/-/- | - |  |  | - | pending (feeder: waits for its head or a slot) |
| FourRoom normal | (d) plain + QRL | -/-/- | - |  |  | - | pending (bm16/existing) |
| FourRoom normal | plain, no head | 64/68/70 | 67.3 |  |  | - | done |
| Scene 20 | FULL: both + sp_exp_q50 | 42/46/48 | 45.3 |  |  | 26919186,26922436,26924344 | done |
| Scene 20 | (a) both, no head | 38/46/56 | 46.7 | -1.3 [-8.0, +5.3] | within spread | - | done |
| Scene 20 | (b) both + QRL | 46/56/44 | 48.7 | -3.3 [-10.0, +3.3] | within spread | - | done |
| Scene 20 | (c) plain + sp_exp_q50 | 46/52/52 | 50.0 | -4.7 [-13.3, +3.3] | within spread | 26924221,26924345 | done |
| Scene 20 | (d) plain + QRL | 42/50/42 | 44.7 | +0.7 [-7.3, +8.0] | within spread | - | done |
| Scene 20 | plain, no head | 48/52/48 | 49.3 | -4.0 [-12.0, +4.0] | within spread | - | done |
| Scene 80 | FULL: both + sp_exp_q50 | 18/14/10 | 14.0 |  |  | 26921572,26927888,26930733 | done |
| Scene 80 | (a) both, no head | 16/14/16 | 15.3 | -1.3 [-8.0, +4.0] | within spread | - | done |
| Scene 80 | (b) both + QRL | 16/18/8 | 14.0 | -0.0 [-6.0, +6.7] | within spread | - | done |
| Scene 80 | (c) plain + sp_exp_q50 | -/-/- | - |  |  | 26927895,26949571,26962473 | pending (queued) |
| Scene 80 | (d) plain + QRL | 12/18/18 | 16.0 | -2.0 [-8.0, +3.3] | within spread | - | done |
| Scene 80 | plain, no head | 12/14/8 | 11.3 | +2.7 [-3.3, +9.3] | within spread | - | done |
| Scene 160 | FULL: both + sp_exp_q50 | -/-/- | - |  |  | - | pending (feeder: waits for its head or a slot) |
| Scene 160 | (a) both, no head | 8/8/6 | 7.3 |  |  | - | done |
| Scene 160 | (b) both + QRL | 10/4/6 | 6.7 |  |  | - | done |
| Scene 160 | (c) plain + sp_exp_q50 | -/-/- | - |  |  | - | pending (feeder: waits for its head or a slot) |
| Scene 160 | (d) plain + QRL | 2/4/6 | 4.0 |  |  | - | done |
| Scene 160 | plain, no head | 4/2/2 | 2.7 |  |  | - | done |
| Scene 240 | FULL: both + sp_exp_q50 | -/-/- | - |  |  | - | pending (me) |
| Scene 240 | (a) both, no head | 2/2/0 | 1.3 |  |  | - | done |
| Scene 240 | (b) both + QRL | -/-/- | - |  |  | - | pending (bm16) |
| Scene 240 | (c) plain + sp_exp_q50 | -/-/- | - |  |  | - | pending (me) |
| Scene 240 | (d) plain + QRL | -/-/- | - |  |  | - | pending (bm16/existing) |
| Scene 240 | plain, no head | 0/0/0 | 0.0 |  |  | - | done |
| AntMaze 6 cells | FULL: both + sp_exp_q50 | -/-/- | - |  |  | 26911804 | pending (feeder: waits for its head or a slot) |
| AntMaze 6 cells | (a) both, no head | -/-/- | - |  |  | - | pending (existing/bm16) |
| AntMaze 6 cells | (b) both + QRL | 56/36/52 | 48.0 |  |  | - | done |
| AntMaze 6 cells | (c) plain + sp_exp_q50 | -/-/- | - |  |  | 26904581 | pending (feeder: waits for its head or a slot) |
| AntMaze 6 cells | (d) plain + QRL | 54/60/62 | 58.7 |  |  | - | done |
| AntMaze 6 cells | plain, no head | -/-/- | - |  |  | - | pending (existing) |
| AntMaze 7 cells | FULL: both + sp_exp_q50 | -/-/- | - |  |  | 26911809 | pending (feeder: waits for its head or a slot) |
| AntMaze 7 cells | (a) both, no head | 4/4/8 | 5.3 |  |  | - | done |
| AntMaze 7 cells | (b) both + QRL | -/-/- | - |  |  | - | pending (bm16) |
| AntMaze 7 cells | (c) plain + sp_exp_q50 | -/-/- | - |  |  | 26904583 | pending (feeder: waits for its head or a slot) |
| AntMaze 7 cells | (d) plain + QRL | 72/70/76 | 72.7 |  |  | - | done |
| AntMaze 7 cells | plain, no head | 2/4/8 | 4.7 |  |  | - | done |

## Where FULL stands (completed pairs only)

- AntMaze normal: vs (a) both, no head: +2.7 [-5.3, +11.3] -> within spread
- AntMaze normal: vs (b) both + QRL: -2.0 [-12.7, +8.7] -> within spread
- AntMaze normal: vs (c) plain + sp_exp_q50: -4.0 [-14.7, +6.0] -> within spread
- AntMaze normal: vs (d) plain + QRL: -10.0 [-18.7, -1.3] -> beaten
- AntMaze normal: vs plain, no head: +33.3 [+21.3, +46.0] -> beats
- AntMaze 5 cells: vs (a) both, no head: +16.0 [+3.3, +28.0] -> beats
- AntMaze 5 cells: vs (b) both + QRL: -12.0 [-22.7, -1.3] -> beaten
- AntMaze 5 cells: vs (c) plain + sp_exp_q50: -16.7 [-28.0, -5.3] -> beaten
- AntMaze 5 cells: vs (d) plain + QRL: -22.0 [-32.7, -10.7] -> beaten
- AntMaze 5 cells: vs plain, no head: +36.0 [+26.7, +45.3] -> beats
- Cube: vs (a) both, no head: -7.3 [-18.0, +3.3] -> within spread
- Cube: vs (b) both + QRL: -2.7 [-14.0, +8.7] -> within spread
- Cube: vs (c) plain + sp_exp_q50: +18.7 [+7.3, +30.0] -> beats
- Cube: vs (d) plain + QRL: +8.7 [-0.7, +17.3] -> within spread
- Cube: vs plain, no head: +12.0 [+1.3, +22.7] -> beats
- Push-T: vs (a) both, no head: -4.7 [-15.3, +5.3] -> within spread
- Push-T: vs (b) both + QRL: +2.7 [-6.0, +11.3] -> within spread
- Push-T: vs (d) plain + QRL: -9.3 [-19.3, +0.7] -> within spread
- Push-T: vs plain, no head: +1.3 [-8.0, +10.7] -> within spread
- Scene 20: vs (a) both, no head: -1.3 [-8.0, +5.3] -> within spread
- Scene 20: vs (b) both + QRL: -3.3 [-10.0, +3.3] -> within spread
- Scene 20: vs (c) plain + sp_exp_q50: -4.7 [-13.3, +3.3] -> within spread
- Scene 20: vs (d) plain + QRL: +0.7 [-7.3, +8.0] -> within spread
- Scene 20: vs plain, no head: -4.0 [-12.0, +4.0] -> within spread
- Scene 80: vs (a) both, no head: -1.3 [-8.0, +4.0] -> within spread
- Scene 80: vs (b) both + QRL: -0.0 [-6.0, +6.7] -> within spread
- Scene 80: vs (d) plain + QRL: -2.0 [-8.0, +3.3] -> within spread
- Scene 80: vs plain, no head: +2.7 [-3.3, +9.3] -> within spread

## AntMaze: three models x head (normal / 5 cells)

| model | head | normal per seed | normal | 5 cells per seed | 5 cells | status |
|---|---|---|---|---|---|---|
| plain | none | 50/38/38 | 42.0 | 8/10/8 | 8.7 | done / done; 42.0 / 8.7 (filed reference) |
| plain | podreg | 72/80/72 | 74.7 | 28/24/28 | 26.7 | done / done |
| plain | podexp | 74/82/76 | 77.3 | 62/58/42 | 54.0 | done / done |
| plain | sp_reg_q50 | 80/80/70 | 76.7 | 46/48/42 | 45.3 | done / done |
| plain | sp_exp_q50 | 84/76/78 | 79.3 | 56/66/62 | 61.3 | done / done |
| plain | qrl | 80/86/90 | 85.3 | 64/68/68 | 66.7 | done / done |
| length loss | none | 48/52/54 | 51.3 | 8/2/4 | 4.7 | done / done; 51.3 / 4.7 (filed reference) |
| length loss | podexp | -/-/- | - | -/-/- | - | pending (queued) / pending (queued) |
| length loss | sp_exp_q50 | 78/80/70 | 76.0 | 46/30/38 | 38.0 | done / done |
| length loss | qrl | 74/74/80 | 76.0 | 64/56/64 | 61.3 | done / done |
| residual + length loss | none | 80/66/72 | 72.7 | 32/30/24 | 28.7 | done / done; 72.7 / 28.7 (filed reference) |
| residual + length loss | podexp | 76/66/74 | 72.0 | 58/46/58 | 54.0 | done / done |
| residual + length loss | sp_exp_q50 | 78/80/68 | 75.3 | 52/44/38 | 44.7 | done / done |
| residual + length loss | qrl | 76/84/72 | 77.3 | 52/52/66 | 56.7 | done / done |

Plain + QRL at 5 cells: 68.7 (66/72/68) from Cloud Bursting, not in this results tree.

## Neighbour-source control (plain model, sp_exp loss; normal / 5 cells)

| neighbours | normal per seed | normal | 5 cells per seed | 5 cells | status |
|---|---|---|---|---|---|
| (a) level-2 latent | 84/76/78 | 79.3 | 56/66/62 | 61.3 | done / done |
| (b) level-1 encoder output, rate matched | -/-/- | - | -/-/- | - | pending (queued) / pending (queued) |
| (b2) 16x16 pixels, rate matched | -/-/- | - | -/-/- | - | pending (feeder: waits for its head or a slot) / pending (queued) |
| (c) random cross-episode | -/-/- | - | -/-/- | - | pending (queued) / pending (queued) |
| no stitched pairs | 74/82/76 | 77.3 | 62/58/42 | 54.0 | done / done |

## Notes (hand-written, updated by the stitched-positives agent)

- Neighbour quality, AntMaze plain model, training split (xy never selects pairs). Median xy distance of matched states / share within 1 unit:
  level-2 latent 0.090 / 100.0%; level-1 encoder output 0.081 / 100.0%; 16x16 pixels 0.067 / 99.6%; random cross-episode 11.0 / 1.7%.
  A within-episode macro-step moves 0.64 units. All three feature spaces find the same place; the level-2 latent is not needed for that here.
- Thresholds: q10 keeps 3,973,929 pairs and q50 keeps 3,999,864 of 4,000,000 candidates: indistinguishable, q50 only (Amendment 1).
- Regulariser heads (R1 SIGReg, R2 VICReg, plain model): trained; validation d(32 macro-steps) / d(1) = 3.1 (sp_sig_w1), 3.0 (sp_sig_w10),
  3.9 (sp_vic) against the filed bar of 8 (podreg 8.9, sp_exp_q50 8.7): the distance is flat. Evaluations are queued last. R3 (SVReg) was dropped.
- DROID: FULL-model level-2 caches built; heads job queued (sp_droid_F). Planner-cost path: waits on the DROID agent's d16_t4 jobs.
- Dec 17 04:30: head trainings for Cube (both models), Push-T plain and FourRoom (both models) died of GPU out-of-memory (four neighbour minings
  at once on one L40S). Fixed (one mining at a time per GPU); reruns are queued and skip the heads that exist (Push-T FULL, Scene FULL, Scene plain).
  Cells marked "waits for its head" for Cube and FourRoom wait on those reruns. AntMaze trainings (4 units) are all alive.
- Dec 17 13:35: the Cube FULL-model head (cube_l2o_fact_uni_resid/sp_exp_q50) was trained by TWO jobs in turn. CPU job 26927699 (node cs610) ran at
  5.8 steps/s against 22 steps/s in the timing job and 24 steps/s for the Cube plain head (same code, same pair count 784,000, 16 threads in use:
  13.5 CPU-cores busy on average). The cause is the node, not the configuration; it is not identified further. I cancelled it and job 26949718 (node cs656)
  (CPU) continues from the last resume file (step 80,000 or 90,000; the RESUMED line in train.log gives the step). Head weights and
  Adam state are restored; the batch sampler is reseeded from seed and step, so the sample stream after the handover differs from an uninterrupted run.
  If the GPU fallback sp_tr_cube starts first, the .owner rule lets only one job train the head.
- Dec 17 15:25: the Push-T plain-model head (pusht_l2o_fixed2/sp_exp_q50) was trained by two CPU jobs in turn: 26927893 reached the 6 h limit at
  step 295,000; job 26965372 continues from the resume file at step 290,000 (same handover rule as the Cube FULL head: weights and Adam state
  restored, sampler reseeded from seed and step).
- Dec 17 15:35: my error on the Cube FULL head. The trainer's time cap (345 minutes) counts training time over all jobs, so the second job
  saved the head at step 220,000 of 300,000. No evaluation used it: I moved it to partial_220k_head.pt before any evaluation was submitted.
  CPU job 26966268 continues from the resume file to 300,000 steps (third job on this head; same handover rule). Every other saved head has
  300,000 of 300,000 steps (checked in each head.pt.json).
