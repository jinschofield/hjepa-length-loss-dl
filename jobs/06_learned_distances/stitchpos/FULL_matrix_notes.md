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
