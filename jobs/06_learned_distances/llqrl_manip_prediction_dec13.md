# Pre-registration, Dec 13 2026: (1) length loss + QRL distance; (2) QRL distance on manipulation

Written before any GPU job of this study was submitted. Results are appended below the line at the end; nothing above it is edited after
submission.

## Common method

- Code: the frozen snapshot `/scratch/js16012/baselines/distance_snap_dec13/burst_dist/code` only (heads.py, build_cache.py,
  train_heads.py, tests). The planner hook is the DISTCOST block in Torch `H-JEPA_official/h_jepa/hierarchical_solver.py`, with
  `DISTCOST_LIB` pointing at the snapshot's heads.py.
- Head: QRL (IQE head), `train_heads.py --kind qrl` defaults, exactly as the Bursting runs: lr 1e-4, Lagrange lr 1e-2, batch 1024,
  gamma 0.99, default head sizes, `sp_offset = max(15, 2 * longest train episode / K)`, 3e5 steps or a time cap (`--max_minutes 400`),
  seed 42. Time unit K = 2 level-1 steps for every model (as the Bursting heads; the hook's start ratio removes any constant scale).
- Training data: level-2 latents of each model's own level-2 encoder on the level-1 cache of the TRAINING split
  (`l3cache/{l1,fourroom_l1,pusht_l1,cube_l1}_train.pt`). The validation split (`*_l1_val.pt`) is used only for the Spearman and flatness
  scores. Evaluation trajectories are never used. build_cache.py checks that the `_fd2` twin has the same level-2 encoder (hash).
- Planner: the model's held-length-2 twin `<model>_fd2` + head term, `DISTCOST_W=1`, `DISTCOST_POW=2` (the term equals the planner's own
  latent cost at the search start, as POSCOST). 3 planner seeds (42, 43, 44) packed on one GPU per evaluation unit.
- Label: "QRL adapted to H-JEPA latents".

## Experiment 1: length loss (LL) + QRL

Models: `ant/l2o_rand_uni{,_ts43,_ts44}` and `fourroom/fourroom_l2o_rand_uni` (training seed 42), twins `*_fd2`.
Tasks: `ant_l2_seg` (3 training seeds), `fourroom_l2_seg` (seed 42); then, if the budget allows, far goals at seed 42:
`ant_l2_seg_d5` and FourRoom 3 doors (`fourroom_l2_seg` + `load_eval_trajs_path=assets/eval_trajs/fourroom_far/fourroom_tp35_cross3_goal115_n50_d1.pt`,
`eval.goal_offset_steps=92`, `eval.eval_budget=322`, the config behind `results/fourroom_l2o_fixed2_fd2/cpu_c3`).

References (success %, planner seeds 42/43/44):

| task | training seed | plain + QRL | LL alone | plain |
|---|---|---|---|---|
| AntMaze normal | 42 | 84/82/82 = 82.7 | 48/52/54 = 51.3 | 42.0 |
| AntMaze normal | 43 | 72/76/82 = 76.7 | 68/76/74 = 72.7 | |
| AntMaze normal | 44 | 80/90/90 = 86.7 | 68/78/60 = 68.7 | |
| AntMaze normal | 3 x 3 mean | 82.0 | 64.2 | 35.1 |
| FourRoom normal | 42 | 100/100/100 = 100 | 98/98/98 = 98.0 | 67.3 |
| AntMaze far (5 cells) | 42 | 66/68/72 = 68.7 | 8/2/4 = 4.7 | 8.7 |
| FourRoom far (3 doors) | 42 | 48/46/42 = 45.3 | 0/2/0 = 0.7 | 1.3 |

LL + residual ("both"): far AntMaze 28.7, far FourRoom 68.0.

Statistic. Paired hierarchical bootstrap (10,000 draws) of LL+QRL minus plain+QRL: resample training seeds (AntMaze normal only), then the
50 tasks (same task file for both arms, paired by task index), success averaged over the 3 planner seeds of each arm. Single-seed cells
(FourRoom, far goals) resample tasks only.

Verdicts (fixed now):
- **The two fixes stack (AntMaze normal):** LL+QRL 3 x 3 mean minus plain+QRL is >= +5 points AND the 95% bootstrap interval excludes 0.
  - **Do not stack / redundant:** difference within (-5, +5) or the interval includes 0.
  - **Interfere:** LL+QRL below plain+QRL with the interval excluding 0.
- **FourRoom normal:** plain+QRL is at the ceiling (100), so stacking cannot be shown there. Pass = no harm: LL+QRL >= 96.
- **Far goals (seed 42, the more informative test):** stack if LL+QRL >= plain+QRL + 10 points with the task-bootstrap interval excluding 0
  (AntMaze far: >= 78.7; FourRoom far: >= 55.3). Also reported against LL+residual (28.7 / 68.0).
- Head quality is reported for each LL model (val Spearman head vs true steps; latent Spearman; flatness one step before the goal at
  N = 4 and 8) next to the plain heads (AntMaze s42 .22 vs latent .16; FourRoom .61 vs .49).

My prediction (before results): LL+QRL is about equal to plain+QRL in AntMaze normal (within 5 points, mean about 80-85): both fix the same
flat-goal-distance problem, so I expect redundancy, not stacking. FourRoom normal 98-100. Far goals: LL+QRL at or slightly above plain+QRL
(AntMaze 65-75, FourRoom 45-60). A risk: LL codes are less smooth for the planner (landscape test, Dec 11), and the head is fitted on
encoded real states while LL plans travel further in imagination, so the head may be less accurate on LL plan ends.

## Experiment 2: QRL on manipulation (plain twins, training seed 42)

Models: `pusht/pusht_l2o_fixed2` and `cube/cube_l2o_fixed2`, twins `*_fd2`. Tasks `pusht_l2_seg`, `cube_l2_seg`. Planner seeds 42/43/44.

References (plain, training seed 42, planner seeds 42/43/44): Push-T 44/32/36 = 37.3 (3 x 3 mean 39.3); Cube 40/48/46 = 44.7 (3 x 3 mean
43.1).

Verdicts (fixed now; paired task bootstrap over 50 tasks, planner-seed mean, QRL minus plain at seed 42):
- **QRL helps:** >= +8 points and the 95% interval excludes 0. **Hurts:** <= -8 points and interval excludes 0. Otherwise **no effect**.
- **Spearman split** (val, head vs true macro-steps, and the planner's own squared latent distance vs steps):
  - Head Spearman >= 0.5 and no gain -> the distance is learnable but not the bottleneck ("no flat-distance problem"), especially if the
    latent Spearman is also >= 0.5 or the latent flatness share is already near the step-count share.
  - Head Spearman < 0.3 and no gain -> "distance hard to learn": the null is not informative about the mechanism.
  - Gain with head Spearman >= 0.3 -> a distance problem existed in that env.

My prediction (before results): Push-T no effect (the Dec 5 offline test found no flat-distance problem there, and the length loss does not
help: 39 vs 37). Cube: no effect or a small gain (< 8): the Cube gain from the length loss is weak (+7, interval includes 0) and Cube plans
reach the goal already in imagination (horizon 2). For Spearman I expect a head Spearman >= 0.5 in Push-T (short, well-covered expert data)
and a lower value in Cube.

## Budget and plan

About 45 Torch GPU-h: 1 GPU smoke job (< 1.5 h), 1 training job (6 QRL heads packed: 4 LL + 2 manipulation, <= 8 h), evaluation units of 3
packed planner seeds (AntMaze normal x 3, FourRoom normal, Push-T, Cube, then AntMaze far and FourRoom far). Anything above the budget is
asked for first.

---
## Results (appended after the runs)
