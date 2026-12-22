# Prediction, filed Dec 17 2026 (about 16:00 EST; job 26971857 was submitted at 16:03:32) before the jobs were submitted

Question (the author's): Push-T's goal distance looks flat against elapsed steps. Is it also flat against how far the BLOCK has moved?
The author expects it is not flat ("block displacement is probably better").

Measure: diag_levelflat.py with three opt-in variables (LF_H5, LF_EVAL_H5, LF_TYP; defaults unchanged). Real distance between two
states = block pose displacement, sqrt(dx^2 + dy^2 + (R dtheta)^2), in units of 10 px. Two variants: pose (R = 50 px per radian) and
position only (R = 0). Same validation pairs and models as before (plain, length loss, residual x 3 seeds, residual + length loss).
Curve C(d) = median squared level-2 distance of pairs at block displacement d / that of random cross-episode pairs.
Known before the run (from the state files, no model): a task's start-to-goal block displacement is 129 px median (pose; quartiles 78, 168)
and 84 px (position). The block does not move in 40 to 47% of level-1 steps.

Prediction (mine): still flat at task scale. The level-2 state also encodes the pusher, which moves at every step, so pairs with a
small block displacement are already far apart in latent space.
- "Flat" (the author's idea refuted) if, for plain, pose variant: C at the task's median displacement (12.9 units) / plateau >= 0.90
  AND C at half that displacement / plateau >= 0.80.
- "Not flat" (the author's idea supported) if C at 12.9 units / plateau < 0.85, or C at half that < 0.65.
- Between: undecided; report the numbers. Also reported: C at zero block displacement (pusher-only change), far-pair Spearman, and
  the same for the residual. Caveat fixed now: 21 validation episodes; the plateau is estimated from the top quarter of the range.

---
## Result (Dec 17, CPU jobs 26971857 pose and 26971859 position, about 1 minute each; results/diag/levelflat_pusht_block{pose,pos}17.json)
Plain, pose variant: saturates (r90) at 31 px of block displacement; the task's median is 129 px. C / plateau: 0.40 at zero block
displacement, 1.01 at half the task's displacement, 0.96 at the task's. Far-pair Spearman (over 100 px) 0.03. Position only: r90 17 px
(task 84 px), 0.53 at zero, 1.02 at half, 0.98 at the task's; far Spearman 0.17.
Residual (3 seeds): r90 31 to 32 px, 0.99 to 1.01 at half the task, 0.92 to 0.94 at the task's. Length-loss models: r90 33 to 34 px (pose).
Expert task trips, plain: 4 steps before the goal 0.92 of the latent distance is left with 0.20 of the block displacement left.
Verdict: prediction CONFIRMED ("flat": 0.96 >= 0.90 and 1.01 >= 0.80). Against block displacement the Push-T distance is flatter than
against elapsed steps: task range / saturation range = 4.2 (pose) and 4.9 (position), against 2.7 with elapsed steps.
Caveat as filed: 21 validation episodes.

Note (Dec 17, 17:40 EST): the clock times first typed in this file's headers were not read from the clock and were up to two hours late. They are corrected above from the scheduler's submission times. The order (text filed, then job submitted) is unchanged.
