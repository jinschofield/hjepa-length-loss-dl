# Relative distance: training seeds 43 and 44

This file reports the test that was filed in /scratch/js16012/tmp/bypass/reldist_prediction_dec19.md, under its amendment of 19 Dec.
The script is the same as at seed 42. The only change is a switch (RD_TS) that adds "_ts43" or "_ts44" to the model names.
All numbers are in results_ts43_44.json (and in results_ts43.json and results_ts44.json). The job is 27242921 (GPU, 2 min 41 s).
The segments and the split are the same as at seed 42: 4000 segments per length in AntMaze and 2566 per length in FourRoom.
All twelve models exist. The script checked the segmentation settings and the weight of the length head of each model before it loaded the model.

## Result

The rule gives SUPPORTED at seed 43 and at seed 44. P1 holds and P2 holds in both environments at both seeds. P3 fails in both environments at both seeds.
The verdict depends on the reading of M2. With the scalar distance, which is the filed target, P2 holds. With the 2-d displacement vector, which is the second reading, P2 fails everywhere, and the rule would give "length only".

## M1. Elapsed Blocks (accuracy on the test half; chance is 0.333)

| Seed | Environment | Model | Linear probe | MLP probe | Own length head |
|---|---|---|---|---|---|
| 42 | AntMaze | plain | 0.372 | 0.395 | none |
| 42 | AntMaze | no loss | 0.336 | 0.400 | (untrained) 0.341 |
| 42 | AntMaze | length loss | 0.998 | 0.998 | 0.970 |
| 43 | AntMaze | plain | 0.369 | 0.402 | none |
| 43 | AntMaze | no loss | 0.338 | 0.384 | (untrained) 0.335 |
| 43 | AntMaze | length loss | 0.997 | 0.997 | 0.953 |
| 44 | AntMaze | plain | 0.429 | 0.503 | none |
| 44 | AntMaze | no loss | 0.468 | 0.522 | (untrained) 0.309 |
| 44 | AntMaze | length loss | 0.997 | 0.996 | 0.875 |
| 43 | FourRoom | plain | 0.354 | 0.354 | none |
| 43 | FourRoom | no loss | 0.343 | 0.345 | (untrained) 0.333 |
| 43 | FourRoom | length loss | 0.999 | 0.998 | 1.000 |
| 44 | FourRoom | plain | 0.351 | 0.356 | none |
| 44 | FourRoom | no loss | 0.332 | 0.342 | (untrained) 0.339 |
| 44 | FourRoom | length loss | 0.997 | 0.981 | 1.000 |

The plain model has only seen length 2. Its numbers at lengths 1 and 3 are out of distribution.

## M2. Displacement (R^2 of a linear probe on the test half)

| Seed | Environment | Model | R^2, scalar distance (filed target) | R^2, 2-d vector (second reading) |
|---|---|---|---|---|
| 42 | AntMaze | plain | 0.355 | 0.639 |
| 42 | AntMaze | no loss | 0.394 | 0.656 |
| 42 | AntMaze | length loss | 0.439 | 0.682 |
| 43 | AntMaze | plain | 0.342 | 0.635 |
| 43 | AntMaze | no loss | 0.384 | 0.647 |
| 43 | AntMaze | length loss | 0.439 | 0.683 |
| 44 | AntMaze | plain | 0.342 | 0.620 |
| 44 | AntMaze | no loss | 0.364 | 0.650 |
| 44 | AntMaze | length loss | 0.453 | 0.685 |
| 43 | FourRoom | plain | 0.274 | 0.650 |
| 43 | FourRoom | no loss | 0.324 | 0.665 |
| 43 | FourRoom | length loss | 0.402 | 0.250 |
| 44 | FourRoom | plain | 0.176 | 0.637 |
| 44 | FourRoom | no loss | 0.218 | 0.656 |
| 44 | FourRoom | length loss | 0.398 | 0.284 |

## M3. Latent Displacement (Spearman correlation, all segments)

| Seed | Environment | Plain | No loss | Length loss |
|---|---|---|---|---|
| 42 | AntMaze | 0.652 | 0.675 | 0.584 |
| 43 | AntMaze | 0.653 | 0.675 | 0.567 |
| 44 | AntMaze | 0.513 | 0.660 | 0.558 |
| 43 | FourRoom | 0.735 | 0.747 | 0.752 |
| 44 | FourRoom | 0.736 | 0.751 | 0.678 |

## Predictions (length loss minus no loss)

| Seed | Environment | P1: linear probe, at least +0.15 and at least 0.80 | P2: R^2 of distance, at least +0.05 | P2 with the vector reading | P3: Spearman, at least +0.10 |
|---|---|---|---|---|---|
| 42 | AntMaze | +0.662, 0.998: holds | +0.044: fails | +0.026: fails | -0.092: fails |
| 43 | AntMaze | +0.659, 0.997: holds | +0.054: holds | +0.035: fails | -0.108: fails |
| 44 | AntMaze | +0.529, 0.997: holds | +0.088: holds | +0.035: fails | -0.103: fails |
| 43 | FourRoom | +0.656, 0.999: holds | +0.078: holds | -0.415: fails | +0.005: fails |
| 44 | FourRoom | +0.665, 0.997: holds | +0.180: holds | -0.372: fails | -0.073: fails |

## The Rule per Seed

- Seed 42: not decidable, because FourRoom has no model without the loss. P2 and P3 fail in AntMaze.
- Seed 43: SUPPORTED (P1 holds, P2 holds in both environments, P3 fails).
- Seed 44: SUPPORTED (P1 holds, P2 holds in both environments, P3 fails).

## Read across the Three Seeds

The length loss makes the duration of a move readable from the latent action at all three seeds (0.997 to 0.999, against 0.33 to 0.47 without the loss).
A linear probe also reads the distance of the move better with the loss. The gain in AntMaze is small and sits near the threshold of 0.05: it is +0.044 at seed 42, +0.054 at seed 43 and +0.088 at seed 44. The gain in FourRoom is +0.078 and +0.180.
The size of the move that the predictor imagines does not follow the real distance better with the loss. In AntMaze it follows the real distance less well at all three seeds (-0.092, -0.108, -0.103).
The support for the rule thus rests on P2 alone, and on the scalar reading of M2. With the vector reading, the loss does not help, and in FourRoom the probe is much worse with the loss (0.25 and 0.28 against 0.66). The same collapse is present at seed 42 (0.091).
The length alone gives an R^2 of 0.154 for the distance in AntMaze and 0.267 in FourRoom. A probe that reads only the duration from the latent action thus gains distance R^2 without any other information about the move. This test does not separate that case from a real gain.

## Limits

- No interval was computed. The AntMaze gains in P2 are within 0.006 to 0.038 of the threshold.
- The linear probe has about 390 inputs in AntMaze and 196 in FourRoom. Its R^2 on the fit half is higher than on the test half.
- At seed 44 in AntMaze, the model without the loss is above chance for the duration (0.468 linear, 0.522 MLP).
