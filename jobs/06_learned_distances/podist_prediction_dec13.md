# Pre-registration: positive-only quasimetric distance heads (written Dec 13 2026, before any run)

Goal set by the author: get QRL's planning gains WITHOUT contrastive or random-pair training.

## Setup

- Frozen PLAIN H-JEPA, training seed 42: AntMaze `l2o_fixed2`, FourRoom `fourroom_l2o_fixed2` (planner uses the `_fd2` twins).
- The head is added to the planner's goal score exactly as the Bursting QRL runs: weight 1, POW 2, scaled to equal the latent term at the
  search start (DISTCOST hook, unchanged).
- Training data: level-2 latents of the TRAINING split only (`l1_train.pt`, `fourroom_l1_train.pt`). Validation split only for scoring.
  Evaluation trajectories never used.
- Same parametrisation as our QRL head: encoder MLP (512, 512) -> 128, projector (512,) -> 2048, IQE 64 x 32, maxmean. Same optimiser
  (Adam 1e-4, batch 1024), same budget (3e5 steps or the time cap, 420 min when packed), same seed 42.
- Pairs: ONLY (s_t, s_{t+2k}) from the SAME training trajectory, same level-1 phase, k >= 1 macro-steps. No random states, no negatives,
  no in-batch contrast, no cross-trajectory pair in any loss term.
  - k sampler (my choice, stated before the run): with probability 0.5 k = 1 (QRL's local transition), otherwise k uniform on
    {1, ..., steps left to the episode end}.
- Variants:
  - **podreg**: Huber(d(s_t, s_{t+k}) - k), delta 1 macro-step. The head learns the in-trajectory step count; it can only be shorter
    across trajectories through the IQE triangle inequality and encoder generalisation.
  - **podsig**: QRL's constrained form with the push term replaced. Objective = SIGReg (LeJEPA's sketch isotropic-Gaussian test, copied
    from H-JEPA `h_jepa/loss.py` without the DDP part, 17 knots, 1024 slices) on the head's IQE input embedding (2048-d), batch = the
    starts and ends of the positive pairs. Constraint E[relu(d(s_t, s_{t+k}) - k)^2] <= eps^2 for ALL sampled k, with QRL's Lagrange
    multiplier (softplus, init 0.01, lr 1e-2, eps 0.25).
    - Units: d = c * IQE(e) with a FIXED constant c (buffer, computed once at construction) such that two independent N(0, I) embeddings
      sit at distance = QRL's push offset max(15, 2 x longest training episode in macro-steps). So SIGReg's isotropic marginal plays the
      role of QRL's push-apart, with the same distance scale QRL pushes random pairs to. c is a constant, not trained on random pairs.
- Reference QRL numbers were produced on Cloud Bursting (A100). Our runs are on Torch. As a same-cluster, same-code control I also retrain
  QRL for AntMaze s42 in the same packed job and evaluate it on AntMaze normal goals only (1 extra unit).

## Reference numbers (training seed 42, planner seeds 42/43/44)

| cell | plain | length loss | QRL (Bursting) |
|---|---|---|---|
| AntMaze normal `ant_l2_seg` | 50/38/38 = 42.0 | 48/52/54 = 51.3 | 82/82/84 = 82.7 |
| FourRoom normal `fourroom_l2_seg` | 64/68/70 = 67.3 | 98.0 | 100 |
| AntMaze far `ant_l2_seg_d5` (5 cells) | 8.7 | 4.7 | 66/72/68 = 68.7 |
| FourRoom far (`far_c3`, 3 doors) | 1.3 | 0.7 | 48/42/46 = 45.3 |

## Measure and thresholds (mean over 3 planner seeds, 50 tasks each; binomial SE about 4 points near 50%)

Gain share f = (variant - plain) / (QRL - plain), with the Bursting QRL as reference (the Torch QRL control is reported beside it; if the
Torch QRL on AntMaze normal differs from 82.7 by more than 10 points, I also report f against the Torch QRL and say so).

- **Gets QRL's gains (primary, AntMaze normal)**: variant >= 77.7 (within 5 points of 82.7; f >= 0.88).
- **Partial**: 62.3 <= variant < 77.7 (0.5 <= f < 0.88).
- **Refuted for that variant**: variant < 62.3 (f < 0.5).
- Secondary cells, "matches QRL": FourRoom normal >= 95; AntMaze far >= 58.7; FourRoom far >= 35.3 (within 10 points on far goals).
- **Overall verdict "QRL's gains without contrastive pairs: YES"**: at least one variant meets the primary criterion AND matches QRL in at
  least 2 of the 3 secondary cells. "PARTIAL": primary partial or met with fewer than 2 secondary matches. "NO": both variants refuted on
  the primary.
- Extension rule (user): AntMaze s43/s44 only if a variant is within 10 points of QRL at s42 (>= 72.7 on AntMaze normal); I ask before
  spending more than about 40 GPU-h in total.

## Predictions (mine)

- **podreg**: AntMaze normal 65-80 (partial to yes); FourRoom normal >= 95; far goals clearly above plain but below QRL (AntMaze far
  35-60, FourRoom far 15-40), because nothing makes cross-trajectory distances short; in-trajectory step counts over-estimate the shortest
  path and the triangle inequality only stitches where encodings overlap.
- **podsig**: less certain. 50-80 on AntMaze normal. Risk: the upper bound only binds for small k; if the Gaussian marginal does not make
  far states far, its distance flattens with range and it behaves like plain on far goals (< 20).
- Collapse check: podsig is "collapsed" if its validation head distance at 32 macro-steps is < 2x its distance at 1 macro-step. Reported.

## Diagnostic (as DESIGN.md)

- Spearman of head distance vs true macro-step count on validation trajectories (within-trajectory pairs, k in {1,2,3,5,8,12,16,24,32}),
  plus the flatness share at N = 4 and 8, from `head.pt.json`. QRL references (Bursting): FourRoom .61, AntMaze about .21-.39; planner
  latent FourRoom .49, AntMaze .16.
- Prediction: podreg Spearman >= .6 in both envs (it directly regresses within-trajectory k), podsig between latent and podreg.
- Caveat stated now: within-trajectory Spearman is what podreg is trained on, so a high Spearman is NOT evidence of planning gain. The
  far-goal cells (cross-trajectory, beyond the normal task range) are the stitching test.

## What refutes what

- Both variants refuted on AntMaze normal while their Spearman is >= QRL's: within-trajectory distance is not what QRL contributes; the
  random-pair push (cross-trajectory separation) is necessary on these latents.
- podreg matches QRL on normal goals but not far goals: positive-only pairs give the normal-range gain; stitching across trajectories at
  range still needs negatives (or another cross-trajectory signal).
- podsig collapsed (check above): SIGReg on the IQE input does not prevent distance collapse under the upper-bound-only constraint.
