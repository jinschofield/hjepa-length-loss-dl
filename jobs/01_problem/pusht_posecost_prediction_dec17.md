# Prediction, filed Dec 17 2026 (about 17:30 EST; the smoke job 26982208 was submitted at 17:33:52) before any planning job with the pose cost ran

Account under test (goalparts_prediction_dec17.md): in Push-T the planner's latent distance does not credit staged progress (the
rotation, then the block's position), and that is why the plain planner fails and why bigger moves (the length loss) do not help.
Causal test, the same design as the maze position-cost test (Dec 5-11): give the planner a cost that credits the parts, change nothing else.

Read-outs (fit_pusht_poseprobe.py, CPU job 26981427, TRAINING episodes only, ridge, linear): from the level-2 state to
[block x, block y, cos, sin] in tolerance units ("block"), and the same plus the pusher's x, y ("all").
Quality, known before this filing (validation R2): block x 0.96, block y 0.91, cos 0.87, sin 0.82, pusher 0.94 / 0.94 (plain, seed 42).
Rank correlation of the read-out goal distance with the true one on validation windows: 0.87 (block), 0.92 (all).
The read-outs are weaker than the maze ones (R2 0.998). A null result can therefore come from the read-out; this is a stated limit.
Hook: POSCOST in hierarchical_solver.py, unchanged, weight 1, added to the latent cost (scaled to equal it at the start state).
Evaluation: pusht_l2_seg, 50 tasks, planner seeds 42/43/44 on one GPU, as every Push-T row. Nothing trained. Evaluation trips not used in the fit.

Cells (training seed 42 first; seeds 43 and 44 of the plain model only after seed 42 is read, same rule):
  A (primary)  plain + block-pose cost
  B            plain + all-parts cost (block and pusher)
  C            length loss + block-pose cost
Baselines (GPU, seed 42): plain 44/32/36 = 37.3; length loss 36/46/36 = 39.3; plain + QRL 48.0; plain + T2G 48.7; residual 45.3.

Predictions:
P1. A - plain >= +8 points (a learned distance gives about +11). SUPPORT if >= +8; PARTIAL if +3 to +8; REFUTED if under +3.
P2. C - A within +-5 points: with a cost that credits the parts, the length loss adds nothing. (If C exceeds A by more than 5, bigger moves
    DO help once progress is visible; that would be a finding for the length loss, reported as such.)
P3. No direction filed for B against A: the pusher parks last on the expert trips, so a pusher term may mislead the early stages.
Paired bootstrap over tasks for each contrast, as in the other tables. Reported whatever the outcome.

Note (Dec 17, 17:40 EST): the clock times first typed in this file's headers were not read from the clock and were up to two hours late. They are corrected above from the scheduler's submission times. The order (text filed, then job submitted) is unchanged.

## Result, cell A (read Dec 17, 23:40 EST; job 26982805, results/pusht_l2o_fixed2_fd2/pusht_l2_seg_poseblock1)
A = plain + block-pose cost: 50 / 48 / 48 = 48.7 (planner seeds 42 / 43 / 44). Plain: 44 / 32 / 36 = 37.3.
A - plain = +11.3 [+2.7, +20.7] (paired percentile bootstrap over 50 tasks, mean of 3 planner seeds, training seed 42).
P1: SUPPORT (>= +8). A cost that credits the block's position and angle recovers about what a learned distance gives (QRL 48.0, T2G 48.7).
Limits: one training seed; the read-out uses privileged pose labels, so this is a diagnostic. Cells B (26982812) and C (26982869) are pending; P2 is not read yet.
