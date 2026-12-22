# Dec 11: is the length-loss gain in the planning landscape? (pre-registered before any run)

Question. The length-loss model (LL, `<env>_l2o_rand_uni`) plans better than plain (`<env>_l2o_fixed2`) in FourRoom (+34, seed 42) and maybe Cube (+10, n.s.), not in Push-T (-6) or AntMaze (-2), although its level-2 predictor is 1.3-2.7x less accurate (predacc_dec11.json). Is LL's planning cost easier for gradient descent? Analogy: the residual's gain came from the gradient path (residual-carry-mechanism).

Script: `landscape_dec11.py ENV`. CPU only, nothing trained. 3 training seeds per arm (42/43/44), 4 envs, 24 models.

## Pairs
- 50 evaluation tasks (`evaltraj_<env>_l1.pt`, the tasks of `<env>_l2_seg`; goal = the task's goal state encoded by the model, as in diag_lenmech_k.py).
- 150 validation pairs: start = real level-2 state, goal = the real level-2 state KT length-2 segments later in the same episode (KT = the planner horizon: AntMaze 9, FourRoom 12, Push-T 8, Cube 2). Push-T uses `pusht_l1_train.pt` (its val cache is tiny), as in predacc_dec11.py.
- 200 pairs per model. Same pairs (same windows) for every model in an env.

## Search (the planner of `<env>_l2_seg`, as in diag_lenmech_k.py)
K = 32 restarts: stored-set (queue) mean + noise of one queue-std per dimension (restart 0 = the mean), clip to the 2-98% box, AdamW lr 0.1, 90 steps, clip after each step, length input held at 2. Cost = the model's own cost: ||imagined final state - goal latent||^2, normalised by ||start - goal||^2 (start cost = 1). Planner stop = early stop (min 30, patience 5, rel 1e-2) on the best restart.

## Measures (median over pairs per model; then mean ± sd over 3 training seeds)
1. (1a) `best_stop`: best normalised cost over restarts at the planner's stop (lower = better). (1b) `near_best`: share of restarts whose cost at step 90 is within 10% of the pair's best (c <= 1.1 best + 1e-3) (higher = fewer bad local minima). (1c) `spread`: median minus best restart cost at step 90.
2. `drop5`: relative cost decrease per AdamW step over the first 5 steps, 1 - (c5/c0)^(1/5), median over pairs and restarts (higher = better). Also `drop03`: relative fall after one plain gradient step of 0.3 queue-std (RMS) from the starting plans.
3. `cos_best`: cosine between minus the cost gradient at step 0 and the straight direction from the restart's start to the pair's best final plan, both in queue-std-whitened coordinates, over restarts other than the best (higher = gradient points to the best solution). Also `cos_own` (to the restart's own final plan).
4. (4a) `first_closer`: share of pairs where the found plan's first imagined state is closer to the goal than the start. (4b) `fidelity`: real candidates from the same start. For each pair, up to 64 real length-2 segments from other episodes whose start lies within the 10% quantile of random start-start distances; Spearman between the model's cost of the candidate's real latent action applied to THIS start and the real (encoded) distance of the candidate's real end to the goal; median over pairs with >= 8 candidates (higher = cost ranking matches reality). Also `fidelity_own` (model applied at the candidate's own start).

## Predictions
Landscape account: LL better than plain on (1)-(3) or on fidelity (4b) in FourRoom (and Cube), NOT in Push-T or AntMaze.

Decision rule, per env and measure: "LL better" = LL better than plain in all 3 seed pairs (same training seed) AND seed-mean difference in the better direction.
- SUPPORTED if at least one of 1a, 1b, 2 (drop5), 3 (cos_best), 4b is "LL better" in FourRoom AND that same measure is not "LL better" in Push-T and not in AntMaze.
- REFUTED if no measure meets this (every measure that favours LL in FourRoom also favours LL in Push-T or AntMaze, or none favours LL in FourRoom).
- Cube is secondary (its gain is not significant); report it without using it for the verdict.

My expectation before running: (2) and (3) favour LL broadly (earlier `grad_rel` 0.11/0.17 plain vs 0.20/0.25 LL in AntMaze/FourRoom, and Push-T shows the same stored-set pattern), so the most likely outcome is that landscape measures favour LL in AntMaze too, i.e. REFUTED as an env-separating account; fidelity (4b) is likely worse for LL given its worse predictor.

## Result (added after the runs, Dec 10 23:15; jobs 26260950/52/53, smoke 26260854; landscape_dec11.json, landscape_table.py)
- The rule returns SUPPORTED on one measure only: fidelity (4b), FourRoom LL 0.531±0.008 vs plain 0.495±0.012 (3/3 seeds). It does not separate Push-T (0.239 vs 0.262) or AntMaze (0.093 vs 0.258). The effect is small, Cube goes the opposite way (0.497 vs 0.575), and fidelity_own does not favour LL in FourRoom (0.972 vs 0.980).
- Landscape measures (1)-(3) do NOT favour LL in FourRoom. near_best is lower (0.135 vs 0.260), spread is higher, cos_best is lower (0.010 vs 0.068) and drop5 is flat. best_stop is lower for LL in FourRoom, Push-T and AntMaze, so it does not separate the envs.
- The registered first_closer (median of a 0/1 value) is uninformative. As a mean it is FourRoom 0.46→0.55, Cube 0.70→0.75, Push-T 0.52→0.51, AntMaze 0.60→0.62.
- Reading: the "easier to optimise" account is refuted. The formal pass is a small fidelity edge that only FourRoom shows.
