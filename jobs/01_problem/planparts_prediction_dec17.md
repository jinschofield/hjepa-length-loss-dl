# Prediction, filed Dec 17 2026 (18:41 EST by the clock) before the job was submitted

Question (the author's): the distance curve saturates in Push-T as in the mazes, yet the plain planner's first plan leaves 22% of the way in
Push-T against 83% (AntMaze) and 77% (FourRoom) (real-task planner logs, ambition_l2). What about Push-T lets its plans arrive?

Account to test ("foothold"; from the Dec 17 per-part table, goalparts_pusht_d17b.json): Push-T's state has several parts. With the block
40-90 px off, the cost is 0.90 with the pusher far and 0.68 with the pusher at its goal position; with the pusher in place the block's
position has a steep slope (0.68 -> 0.21 -> 0.07). So the search has a first descent direction (the pusher), and each part that closes
gives the next one a slope. A maze has one part, so there is no foothold.

Diagnostic: levelflat/diag_planparts.py (the search of diag_lenmech_k.py unchanged: 50 evaluation tasks, 32 starts, 90 iterations, the
planner's box and early-stop rule). New: the plan's END state is read with the pose read-outs (pose_probe_all.pt, Push-T; pos_probe.pt,
mazes) at iterations 0, 5, 10, 20, 30, 45, 60, 89. Per part: read-out distance to the goal / that of the start state (median over tasks).
The read-outs are linear and imperfect (R2 0.82-0.96); the start-state read-out error against the true state is reported.

Predictions:
F1. Push-T, plain (3 training seeds): at iteration 10 and at 20 the pusher part has less left than the block's position and than the
    angle, by at least 0.15, in at least 2 of 3 seeds. Fails if the block's position or the angle closes as early as the pusher (within 0.05) or earlier.
F2. Push-T, plain: at the last iteration all three parts have under 0.5 left (the plan imagines the whole task).
F3. AntMaze and FourRoom, plain: the xy read-out has 0.7 or more left at the last iteration (the plan does not move toward the goal).
If F1 fails the foothold account is not the reason, and the question stays open. Reported whatever the outcome.

---
## Result (Dec 17, CPU jobs 26989332 / 34 / 36; results/diag/planparts_{pusht,ant,fourroom}_d17.json)
Share left of each part, read from the plan's end state (pusher / block position / angle), plain Push-T:
  iteration 10: seed 42 0.48 / 0.69 / 0.64; seed 43 0.45 / 0.73 / 0.56; seed 44 0.45 / 0.69 / 0.61
  iteration 20: seed 42 0.40 / 0.47 / 0.59; seed 43 0.42 / 0.49 / 0.53; seed 44 0.35 / 0.58 / 0.48
  last:         seed 42 0.13 / 0.22 / 0.26; seed 43 0.16 / 0.25 / 0.16; seed 44 0.14 / 0.16 / 0.15
F1 UNDECIDED. The pusher leads at every seed and iteration, by 0.07 to 0.28. The filed margin (0.15 over both other parts at both
   iterations) is met at no seed in full. The fail clause (another part within 0.05 or earlier) is not met either. It is already ahead at
   iteration 0 (0.68-0.79 against 0.80-1.00). The parts close together, not one after the other. The foothold account is not established.
F2 CONFIRMED: all parts under 0.5 at the last iteration at all three seeds.
F3 HOLDS in AntMaze (xy 0.74 left) and MISSES in FourRoom by 0.02 (0.68 left; filed 0.70). Cost left 0.85 and 0.81.
Read-out error on the task states (median): block 20-21 px, angle 8-9 degrees, pusher 26-31 px.

Not predicted (observation): the search changes mostly the LAST imagined steps. In the final plain plans the last two imagined steps
close, of each part: Push-T block 0.59 / 0.65 / 0.59, angle 0.49 / 0.50 / 0.38, pusher 0.73 / 0.84 / 0.59 (seeds 42 / 43 / 44);
AntMaze xy 0.15; FourRoom xy 0.10. The last Push-T step alone moves the block about 33 px and 28 degrees and the pusher about 80 px
(real top-level steps: block mean 16, 90th percentile 51 px; angle 9 and 30 degrees; pusher median 72 px).
Account suggested by this (formed AFTER the data, so not a confirmed prediction): a Push-T goal is a few top-level moves away
(task size / mean change per top-level step: pusher 2.2, block position 4.6; mazes 9.9 and 12.9), so the end of the plan reaches the
part of the distance that still slopes. Elapsed steps overstate the distance in Push-T because the expert's path is indirect.
Unfiled check with results that existed since Dec 1 (training seed 42, 3 planner seeds, 50 tasks; goal 150 and 200 steps ahead are
drawn from long TRAINING episodes): length loss minus plain at goals 75 / 100 / 125 / 150 / 200 steps ahead =
+2.0 / -6.7 / -2.0 / +4.7 / +13.3 [+3.3, +23.3]. Plain falls 37.3 -> 20.0; the length loss holds 39.3 -> 33.3.
The percentile bootstrap undercovers at this size; one training seed.

Correction (Dec 17, later): the "2.2 and 4.6 moves" line above left out the angle. Task size over the real change per top-level step
(goalparts_*_d17*.json), at the mean step and at the 90th-percentile step: see the table printed into the session; the angle is about
10 moves at the mean step (the same as the mazes) and 3 at the 90th-percentile step. Push-T's change per step is bursty (block median
4 px, 90th percentile 51 px). The account must say "one or two LARGE real moves cover most of a Push-T task", not "few moves" at the mean rate.
