# Prediction, filed Dec 17 2026 (about 16:10 EST; job 26972814 was submitted at 16:11:33) before the jobs were submitted

The author's idea: for Push-T the flat-distance measurements miss the point. Push-T is incremental and rotation-based, so something
else should be measured: the distance TO THE GOAL in the task's own terms, and what the planner's cost actually tracks.

Known before the run (levelflat_*_d16.json, expert trips): the share of the latent distance left 1 / 2 / 4 / 8 steps before the goal is
0.34 / 0.60 / 0.92 / 1.01 in Push-T, 0.35 / 0.71 / 0.97 / 1.02 in AntMaze, 0.35 / 0.65 / 0.97 / 0.94 in FourRoom. So distance-to-goal
flatness alone does not separate Push-T from the mazes.

Diagnostic: levelflat/diag_goalparts.py (CPU, read-only), Push-T, AntMaze, FourRoom; plain, length loss, residual, both (training seed 42).
Push-T success rule (env.py): pusher+block position within 20 px AND block angle within 20 degrees. Parts of a (state, goal) pair:
pusher distance dp, block position distance db, block angle da.

Predictions (mine; confidence moderate at best):
G1. The cost tracks the pusher more than the block's angle. In the rank regression of cost on (dp, db, da) over all same-episode pairs,
    the coefficient of dp is the largest and that of da is the smallest. Fails if da has the largest coefficient.
G2. The expert's path is less monotone in Push-T than in the mazes. Share of far steps (more than 4 steps before the goal) at which
    the pusher gets closer to its goal position: below 0.70 in Push-T. Share at which xy gets closer in the mazes: above 0.85.
    Fails if the Push-T share is within 0.10 of the mazes'.
G3. The task needs about as many top-level steps in Push-T as in the mazes (task size / mean change per 2 level-1 steps within a
    factor of 1.5 for the block parts). If Push-T needs far more, "incremental" is a real difference of scale. No strong view.
G4. In the benchmark's tolerance units, the cost saturates within 3 tolerances while the task starts more than 5 tolerances away.
The result is reported whatever it is; the author's reading is supported by a failure of G1's ordering toward rotation being ignored
(da coefficient near zero while the task is mostly rotation), by G2, or by G3 showing a scale gap.

## Addendum, Dec 17 (about 16:15 EST; job 26973815 was submitted at 16:16:25), filed before the follow-up job; the first results are known and recorded below after it
Seen in the first run: on the expert trips the rotation is done first (17% of the angle left 8 steps before the goal), then the block's
position (55% left at 8 steps, 21% at 4), then the pusher (45% left at 4 steps). The cost is 1.02 of its start value at 8 and at 12 steps.
With the block's position and the pusher near, the cost does rise with rotation (0.07 at 13 degrees, 0.74 at 52 degrees).
New question: is progress in ONE part visible to the cost while the OTHER parts are still off (joint saturation)?
Prediction G5: with the block 40 to 90 px off in position and the pusher more than 60 px off, the cost changes by less than 0.15 (of the
random-pair level) between rotation under 10 degrees and rotation over 60 degrees. Fails if it changes by 0.30 or more.

---
## Results (Dec 17; CPU jobs 26972814 / 16 / 18 and 26973815; results/diag/goalparts_{pusht,ant,fourroom}_d17.json, goalparts_pusht_d17b.json)
Plain model unless stated; the other three models agree within 0.05 on every number below.
G1 PARTLY WRONG. Rank-regression coefficients, all pairs: block position 0.39, pusher 0.33, angle 0.22 (R2 0.58). The angle is the smallest
   as predicted, but the pusher is not the largest. With the block still (under 3 px, 2 degrees) the pusher alone raises the cost to 0.33 of
   the random-pair level at most. My earlier statement "the score mostly tracks the pusher" is refuted.
G2 CONFIRMED. Share of far steps of the expert trips at which the part gets closer to the goal: Push-T pusher 0.65, block position 0.47,
   angle 0.55; AntMaze xy 0.93; FourRoom xy 1.00. Path length / net displacement: Push-T pusher 3.64, AntMaze 1.27, FourRoom 1.11.
G3 NO SCALE GAP on means: task size / mean change per top-level step = 4.6 (block position), 9.5 (angle), 2.2 (pusher); AntMaze 9.9,
   FourRoom 12.9. But the change is bursty: per top-level step the block moves 4 px median, 16 mean, 51 at the 90th percentile; the angle
   2.3 / 9.4 / 30 degrees.
G4 FAILED. In tolerance units the cost reaches 90% of its plateau at 9.2 tolerances; a task starts 10.2 tolerances away (ratio 1.1, against
   2.7 with elapsed steps and 4.2 with block displacement). The answer to "is Push-T flat" depends on the axis.
Order of the expert trips (50 tasks; share of the start value left 12 / 8 / 4 / 2 steps before the goal): angle 0.52 / 0.17 / 0.03 / 0.01;
   block position 0.95 / 0.55 / 0.21 / 0.06; pusher 0.71 / 0.71 / 0.45 / 0.20. Squared cost left: 1.02 / 1.02 / 0.84 / 0.36.
   The rotation comes first, then the translation, then the pusher parks.
G5 CONFIRMED (joint saturation). Block 40-90 px off and pusher over 60 px off: cost 0.90 / 0.85 / 0.80 / 0.88 / 0.96 at rotation
   4 / 15 / 29 / 49 / 90 degrees (change 0.06, not monotone). Block within 10 px and pusher within 40 px: 0.02 / 0.07 / 0.21 / 0.65 / 0.70.
Reading (mine, not yet tested by an intervention): each part has a slope only when the other parts already match. The first half of a
Push-T task (the rotation) lowers the cost by 0.1 at most. A bigger top-level move does more of one stage and still lands on the plateau.
Open test: does a learned distance (QRL, T2G head) fall with rotation while the position is off?

## Addendum 2, Dec 17 (about 16:20 EST; job 26974823 was submitted at 16:21:57), filed before the head job
Test: the same Push-T tables with the learned distances on the plain model's level-2 latents (QRL head squared, T2G head unsquared, as
the planner uses them; heads distheads_llqrl/pusht_l2o_fixed2/qrl and distheads_t2g/pusht_l2o_fixed2/t2g, training seed 42).
Prediction G6: with the block 40 to 90 px off and the pusher over 60 px off, each head's distance (as a share of its random-pair level)
falls by at least 0.15 from rotation over 60 degrees to rotation under 10 degrees (the latent cost: 0.06). And on the expert trips, 8 steps
before the goal, each head has less than 0.90 of its start value left (latent cost: 1.02).
Fails for a head if its change is under 0.10 or it has 0.97 or more left at 8 steps. A failure means the staged-progress account does
not explain why a learned distance gains in Push-T.

## Result of addendum 2 (CPU job 26975409; results/diag/goalparts_pusht_d17heads.json; plain model's latents, training seed 42)
Share of the start value left on the expert trips, 12 / 8 / 4 / 2 steps before the goal:
  latent cost (squared) 1.02 / 1.02 / 0.84 / 0.36;  QRL (squared) 0.62 / 0.24 / 0.06 / 0.03;  HILP (squared) 0.62 / 0.28 / 0.08 / 0.04;
  T2G (unsquared) 0.98 / 0.90 / 0.76 / 0.53.  Far steps at which the value falls: latent 0.55, QRL 0.83, HILP 0.75, T2G 0.67.
Rotation with the block 40-90 px off and the pusher over 60 px off, value at 90 degrees -> 4 degrees, as a share of the task's start value:
  latent 1.01 -> 0.95;  QRL 0.50 -> 0.14;  HILP 0.44 -> 0.16;  T2G 0.86 -> 0.78.
G6: the unit I filed (share of the random-pair level) was wrong for QRL: its same-episode distances are 7% of its random-pair level, so
by the letter QRL changes 0.02 and fails the first half. In shares of the task's start value QRL falls 0.36 and HILP 0.28. Both pass
the trip criterion (0.24 and 0.28 left at 8 steps). T2G does not pass: 0.90 left at 8 steps (criterion: under 0.90), rotation credit 0.08.
Verdict: SUPPORTED for QRL and HILP, NOT for T2G. T2G gains as much as QRL in Push-T (48.7 against 48.0) while it credits the rotation
little, so the staged-progress account does not explain T2G's gain. Open.
Length loss on the same measures: cost left 4 steps before the goal 0.84 -> 0.72; saturation 9.2 -> 10.4 tolerances; success 39.3 -> 37.1.

Note (Dec 17, 17:40 EST): the clock times first typed in this file's headers were not read from the clock and were up to two hours late. They are corrected above from the scheduler's submission times. The order (text filed, then job submitted) is unchanged.
