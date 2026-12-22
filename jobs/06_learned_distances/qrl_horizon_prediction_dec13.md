# QRL beyond the AntMaze training horizon (filed 2026-12-13 15:00 EST, before results)
Jobs 26500566 (ant_l2_seg_c6, 6 cells) and 26500567 (ant_l2_seg_d7, 7 cells), Torch, plain l2o_fixed2_fd2 + QRL head (Bursting, ant s42,
md5 22c8a6dc...), DISTCOST weight 1, POW 2, planner seeds 42/43/44.
References (seed 42): plain 4.7 at 6 cells, 4.7 at 7 cells; length loss + residual 6.0 / 5.3; QRL at 5 cells 68.7 (plain 8.7).
- Composes: QRL mean >= 30% at 6 cells (and >= 20% at 7). Supports "a learned quasimetric stitches beyond the data; world-model-only methods do not".
- Fails like the others: QRL mean <= 10% at 6 cells. Then no method here composes beyond the training horizon (shared limitation).
- In between: partial; report as is.

## Outcome (2026-12-13 ~19:00 EST)
6 cells (ant_l2_seg_c6): 62 / 54 / 60 = 58.7%. 7 cells (ant_l2_seg_d7): 70 / 72 / 76 = 72.7%. Verdict: COMPOSES (pre-registered >= 30 / >= 20).
Note: the 6- and 7-cell task sets come from different generators (ood_pieces/ant_cells6 vs expert_grid_d7), so 7 > 6 is not a contradiction.
