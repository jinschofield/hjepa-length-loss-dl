# Prediction, filed Dec 16 before any level-1 number was computed

Question. In H-JEPA, does the planner's goal distance get flatter as you go up the hierarchy?

## What is measured

Model: plain (`l2o_fixed2`, training seeds 42/43/44 where they exist). Validation and expert trips only. Nothing is trained.

- Level 1 score: squared distance between two level-1 latents (`embed_0` of level 1; the flat planner's cost, `JEPA.criterion`).
- Level 2 score: squared distance between two level-2 states (`enc2(z1)`; the top planner's cost).
- Level 3 score (AntMaze only, older `l3_fixed2`, authors' level 2 below it): squared distance between two level-3 states.
- The level-2 encoder is a per-state map of the level-1 latent. So the level-2 score can be read at every level-1 step. This puts both levels at EQUAL real distance.
- Real distance: xy distance in units of the median xy move of one level-1 step (AntMaze, FourRoom); elapsed level-1 steps on the same trajectory (Cube, Push-T, Scene). One level-1 step = 5 frames.
- Curve C_L(r) = median score of pairs at real distance r / median score of random pairs from different episodes. 1.0 = as far apart as two unrelated states.

Numbers per level:
- (a) trip curve: |s - goal| / |start - goal| (norm, as in the Dec 5 numbers) against real distance left / total.
- (b) Spearman of the score with the real distance: near pairs (real distance < 4 level-1 moves) and far pairs (> 10 level-1 moves).
- (c) r90: the smallest real distance at which C_L reaches 90% of its plateau (plateau = median of C_L over the top quarter of the measured range). Given in level-1 moves and in that level's own steps (level 2: 2 level-1 steps; level 3: 4).
- Planning range of each level in level-1 steps: AntMaze L1 4, L2 18 (L3 20); FourRoom 2, 24; Push-T 2, 16; Cube 2, 4; Scene 2, 4.

## Two explanations

- (i) Representation: at equal real distance the upper level's score is flatter. Test: r90 smaller, far Spearman lower, C_L(r)/plateau higher at level 2 than at level 1 for the same pairs.
- (ii) Horizon: the score is equally flat at equal real distance, but the upper level plans over a longer range, so more of its planning range lies beyond r90.

## Prediction

P1 (representation, the main call). I predict (i) is FALSE in AntMaze and FourRoom: at equal real distance, level 2 is not flatter than level 1.
 - "Flatter at level 2" in numbers = at least two of these three hold, in at least 2 of the seeds:
   1. r90(L2) <= r90(L1) / 1.5 in level-1 moves.
   2. Far-pair Spearman(L2) <= Spearman(L1) - 0.10.
   3. One level-2 step before the goal (expert trips), the share of the start-to-goal latent distance still seen is higher at level 2 by >= 0.10.
 - I predict fewer than two hold. Reason: the level-2 state is a function of one level-1 latent, and the level-1 latent already has no metric beyond a few moves.
 - Refuted if two or three hold in both AntMaze and FourRoom. Then "flat goal distance" is a property of the upper level.

P2 (horizon). I predict (ii) is TRUE in AntMaze and FourRoom: planning range / r90 is at least 2 times larger for level 2 than for level 1, and the level-1 planning range (4 and 2 level-1 steps) is at or below its r90 while the level-2 range (18 and 24) is at least 2 times r90.
 - Refuted if the level-1 range is also more than 2 times its r90, or if the level-2 range is below its r90.

P3 (level 3, AntMaze). Level 3 is not flatter than the authors' level 2 at equal real distance (same three criteria, compared on the level-2 grid). Low confidence.

P4 (Scene). The score is NOT flat at the range Scene tasks use (4 level-1 steps; 16 for the long tasks): C_L(4) <= 0.5 of the plateau at both levels, and far Spearman >= 0.25 at both levels (AntMaze: <= 0.10 at level 2).
 - Refuted if C_L(4)/plateau >= 0.9 in Scene.

P5 (Cube, Push-T). r90 in level-1 steps is at or above the level-2 planning range in Cube (4). Push-T reaches its plateau inside the level-2 range (16) but its far Spearman stays >= 0.2. Low confidence.

## What each outcome means for the project

- P1 and P2 hold: the flat goal distance is a property of RANGE, and the hierarchy meets it because the top level is the one that plans far. It is still a fair problem to study in a hierarchical JEPA (the top level is where it bites), but the claim "the upper representation is flatter" must not be made.
- P1 refuted: the upper level's state itself loses range. Then the analogy with the residual project (effects change with the level) holds for the representation.

---
# Verdict, Dec 16 (after the runs; jobs 26877792-96, CPU, nothing trained)

Files: tables `/scratch/js16012/tmp/bypass/levelflat/levelflat_tables_d16.md`, figure `levelflat_d16.pdf` / `.png` in the same folder, raw `hjepa_home/results/diag/levelflat_<env>_d16.json`.

P1 HOLDS. The upper level's score is not flatter at equal real distance. None of the three criteria holds in either env.
- AntMaze: r90 = 3.2 moves (level 1) and 3.9 [3.9, 4.0] (level 2). Far Spearman 0.00 and 0.03. Two level-1 steps before the goal (20% of the way left): level 1 still sees 0.82 of the start distance, level 2 sees 0.71 [0.70, 0.71].
- FourRoom: r90 = 6.3 and 6.1 moves. Far Spearman 0.15 and 0.21. Before the goal (16% left): 0.64 and 0.66.
- If anything, level 1 is the flatter one in AntMaze.

P2 HOLDS in FourRoom, HOLDS IN PART in AntMaze.
- Range each level must score over (expert-trip speed; level 2 capped by the task's start-to-goal distance) / r90: AntMaze level 1 = 1.9 (6.0 moves), level 2 = 4.5 (17.4 moves); FourRoom level 1 = 0.6 (3.5 moves), level 2 = 3.6 (21.9 moves).
- First clause (ratio at least 2 times larger for level 2): holds, 2.4 times and 6 times.
- Second clause (level-1 range at or below its r90): holds in FourRoom, fails in AntMaze (1.9; the refutation line was 2). In AntMaze the end of level 1's 4-step horizon already sits on the plateau. Its handed-down subgoal (one segment, about 3 moves) does not.

P3 HOLDS (2 level-3 models, one base seed). Level 3 is less flat than the authors' level 2 under it: r90 5.9 against 4.3 moves, far Spearman 0.13 against 0.07.

P4 HOLDS. Scene at 4 steps: C = 0.10 of the plateau at both levels. The curve still rises at 63 steps (0.8 of a random pair). Far Spearman 0.34 at both levels (AntMaze, by elapsed steps or xy: 0.00 to 0.03 by xy).

P5: Cube holds (r90 22 to 28 steps against a range of 4). Push-T half fails: plateau inside the level-2 range (r90 5.5 to 5.9 steps against 15) as predicted, but far Spearman is -0.10, not >= 0.2. Push-T validation has only 21 episodes of 15 to 33 steps, so the far number is weak.

Not predicted, noted:
- AntMaze validation episodes travel for 20 to 30 steps and then stay near their goal. Elapsed time is not distance there; use the xy curve for AntMaze.
- The planning-range conversion in the first draft of the table (median net move of validation pairs) was wrong for AntMaze for this reason; replaced by the expert trips' speed before reading P2.
- In the hierarchical planner level 1 scores its subgoal in the level-2 state space (`goal_embed_0_in_upper_space`). The level-1 latent score above is what the flat planner uses.
