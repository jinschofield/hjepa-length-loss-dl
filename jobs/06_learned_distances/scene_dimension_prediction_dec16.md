# Filed prediction, 2026-12-16 23:10 EST, before any learned-distance result in Scene exists

Hypothesis (Jin): a contrastive quasimetric (QRL) helps planning less as more things can change in the environment, because random
negative pairs become trivially far apart. In such environments the world model, not the learned distance, carries the planning.

Evidence so far (training seed 42, 3 planner seeds): QRL's gain over the plain planner is +40.7 in AntMaze, +10.7 in Push-T, +3.3 in Cube.
Scene (arm + cube + drawer + window + buttons) is the fixed test environment. It was chosen before its numbers exist.

Predictions for Scene (plain twin, training seed 42, planner seeds 42/43/44, 50 tasks):
P1. plain + QRL minus plain is at most +5 points at the 20-step goals AND at the 80-step goals.
    The hypothesis FAILS if the gain is +10 or more at either goal set.
P2. Time ranking (anchored Spearman, all windows) of the QRL head falls from the 16-dimension view to the 4-frame-stack view in Scene.
    The hypothesis FAILS if it rises by more than 0.03.
P3. Residual + length loss (no learned distance) is at least as good as plain + QRL at both goal sets (difference >= -3 points).
Reported whatever the outcome. If every method is at the floor at the 80-step goals (all within 5 points of plain), that goal set
is reported as uninformative, not as support.
Not tested here: QRL as its own model-free agent. The published OGBench numbers are the reference for that.

## Addendum, 2026-12-17 (appended before any long-goal run; the text above is unchanged)

A diagnostic made after the filing (levelflat/levelflat_tables_d16.md) shows that the latent goal distance of the Scene models is not flat at the
20-step and 80-step goals. It still rises at 63 level-1 steps, at about 0.8 of the random-pair level.
A learned distance can help only where the planner's own distance is flat. P1 and P3 at the 20-step and 80-step goals therefore test the hypothesis weakly.
New goal sets: 160 raw steps, and 240 raw steps if the validation episodes allow it. Same generator, same validation split, 50 tasks, seed 42.
Planner step budget = 1.5 x the goal offset (the rule of the 20-step and 80-step configs: 30 and 120).
Rule fixed now:
- The flatness check is extended to these offsets (plain Scene model, validation latents). If the normalised distance is flat there
  (at or above 0.9 of its plateau), the long-goal set is the informative test of P1 and P3, with the same thresholds:
  P1 fails if plain + QRL minus plain is +10 or more; P3 holds if residual + length loss is within 3 points of plain + QRL or above it.
- If the distance is not flat there either, the long-goal set is reported with that caveat and is not counted as a decisive test.
- If every method is within 5 points of plain at a long-goal set, that set is reported as uninformative, not as support.
- The number of object states that differ between start and goal is recorded per task, to show how many things change.
