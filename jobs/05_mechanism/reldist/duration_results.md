# Does Knowing the Duration of a Move Help? Results of the Tests Filed on 19 Dec

The tests are filed in /scratch/js16012/tmp/bypass/duration_prediction_dec19.md. All numbers are in duration_results.json (and in duration_ts42.json, duration_ts43.json and duration_ts44.json).
The code is /scratch/js16012/H-JEPA_official/h_jepa/diag_reldist.py with RD_DUR=1. The models, the validation segments and the split are the same as in the relative-distance test.
The jobs are 27246106 (CPU smoke) and 27246107 (GPU, 3 min 59 s). A first smoke job, 27245778, failed, and the GPU job 27245779 that depended on it was cancelled by the scheduler before it started.
AntMaze has 4000 segments per duration (12000 in total). FourRoom has 2566 per duration (7698 in total). The probes of D1 are fitted on one half and scored on the other half.

## Result

- D1 fails as filed. It holds in three of the four cells. At seed 44 in AntMaze, the model without the loss reads the duration at 0.468, which is 0.135 above chance.
- D2 fails in every cell. The length-loss model has a higher forward error than the model without the loss, by 17% to 233%.
- D2b holds in every cell. The error of the length-loss model rises by a factor of 9 to 45 when the duration input is swapped. The model without the loss shows a rise of the same order.
- D3a fails in every cell. In AntMaze the ratio is lower with the loss.
- D3b is not measurable. No existing planner log holds the latent actions that the planner picked.
- Rule: the forward-model route is NOT SUPPORTED. The farther-moves route is NOT SUPPORTED. The precondition D1 also fails in one cell, so neither route would be claimed in any case.

## D1. Duration Read from the Latent Action (linear probe, accuracy on the test half; chance is 0.333)

| Seed | Environment | Model | From (z_t, u) | From u alone |
|---|---|---|---|---|
| 42 | AntMaze | plain | 0.372 | 0.394 |
| 42 | AntMaze | no loss | 0.336 | 0.330 |
| 42 | AntMaze | length loss | 0.998 | 1.000 |
| 43 | AntMaze | plain | 0.369 | 0.393 |
| 43 | AntMaze | no loss | 0.338 | 0.332 |
| 43 | AntMaze | length loss | 0.997 | 0.999 |
| 44 | AntMaze | plain | 0.429 | 0.435 |
| 44 | AntMaze | no loss | 0.468 | 0.482 |
| 44 | AntMaze | length loss | 0.997 | 0.998 |
| 42 | FourRoom | plain | 0.360 | 0.389 |
| 42 | FourRoom | no loss | no model | no model |
| 42 | FourRoom | length loss | 0.998 | 1.000 |
| 43 | FourRoom | plain | 0.354 | 0.371 |
| 43 | FourRoom | no loss | 0.343 | 0.344 |
| 43 | FourRoom | length loss | 0.999 | 1.000 |
| 44 | FourRoom | plain | 0.351 | 0.372 |
| 44 | FourRoom | no loss | 0.332 | 0.343 |
| 44 | FourRoom | length loss | 0.997 | 0.999 |

Prediction: no loss within 0.10 of chance in both environments at both seeds (43 and 44), and length loss at least 0.80.
- AntMaze, seed 43: holds (0.338 and 0.332; length loss 0.997).
- AntMaze, seed 44: fails (0.468 and 0.482 are 0.135 and 0.149 above chance; length loss 0.997).
- FourRoom, seed 43: holds (0.343 and 0.344; length loss 0.999).
- FourRoom, seed 44: holds (0.332 and 0.343; length loss 0.997).
- AntMaze, seed 42 (reported next to them): holds (0.336 and 0.330; length loss 0.998).
D1 fails as filed because of one cell. The gap between the two models is still large in that cell (0.997 against 0.468).

## D2. One-Step Error of the Upper Level, with the True Duration as Input

The error of one duration is the sum of ||P(z_t, u, l) - z_{t+l}||^2 over its segments, divided by the sum of ||z_{t+l} - z_t||^2. A lower value shows a more accurate forward model. The last column is the mean over the three durations.

| Seed | Environment | Model | Duration 1 | Duration 2 | Duration 3 | Mean |
|---|---|---|---|---|---|---|
| 42 | AntMaze | plain | 0.765 | 0.100 | 0.338 | 0.401 |
| 42 | AntMaze | no loss | 0.087 | 0.114 | 0.131 | 0.110 |
| 42 | AntMaze | length loss | 0.100 | 0.133 | 0.136 | 0.123 |
| 43 | AntMaze | plain | 0.762 | 0.100 | 0.340 | 0.401 |
| 43 | AntMaze | no loss | 0.086 | 0.114 | 0.133 | 0.111 |
| 43 | AntMaze | length loss | 0.099 | 0.148 | 0.143 | 0.130 |
| 44 | AntMaze | plain | 0.530 | 0.073 | 0.350 | 0.318 |
| 44 | AntMaze | no loss | 0.082 | 0.102 | 0.121 | 0.101 |
| 44 | AntMaze | length loss | 0.109 | 0.164 | 0.154 | 0.142 |
| 42 | FourRoom | plain | 0.849 | 0.012 | 0.163 | 0.341 |
| 42 | FourRoom | no loss | no model | | | |
| 42 | FourRoom | length loss | 0.101 | 0.020 | 0.019 | 0.047 |
| 43 | FourRoom | plain | 0.847 | 0.011 | 0.161 | 0.340 |
| 43 | FourRoom | no loss | 0.030 | 0.013 | 0.012 | 0.019 |
| 43 | FourRoom | length loss | 0.063 | 0.015 | 0.020 | 0.033 |
| 44 | FourRoom | plain | 0.812 | 0.012 | 0.166 | 0.330 |
| 44 | FourRoom | no loss | 0.030 | 0.013 | 0.012 | 0.018 |
| 44 | FourRoom | length loss | 0.110 | 0.057 | 0.017 | 0.061 |

The plain model has only seen duration 2. Its rows at durations 1 and 3 are out of distribution.

Prediction: the mean error of the length-loss model is at least 5% lower than the mean error of the model without the loss.
- AntMaze, seed 43: fails. The error is 17% higher with the loss (0.130 against 0.111).
- AntMaze, seed 44: fails. The error is 41% higher (0.142 against 0.101).
- FourRoom, seed 43: fails. The error is 76% higher (0.033 against 0.019).
- FourRoom, seed 44: fails. The error is 233% higher (0.061 against 0.018).
- AntMaze, seed 42 (reported next to them): fails. The error is 11% higher (0.123 against 0.110).
The second reading (the median over segments of the same ratio) gives the same sign in every cell: 12%, 16%, 58%, 87% and 252% higher with the loss.

## D2b. The Duration Input Swapped (1 for 3 and 3 for 1), Latent Action Unchanged

The table gives the mean error over the three durations. Segments of duration 2 are not changed by the swap.

| Seed | Environment | Model | True input | Swapped input | Rise |
|---|---|---|---|---|---|
| 42 | AntMaze | length loss | 0.123 | 1.610 | 13.1 times |
| 42 | AntMaze | no loss | 0.110 | 0.931 | 8.4 times |
| 43 | AntMaze | length loss | 0.130 | 1.196 | 9.2 times |
| 43 | AntMaze | no loss | 0.111 | 0.942 | 8.5 times |
| 44 | AntMaze | length loss | 0.142 | 1.456 | 10.2 times |
| 44 | AntMaze | no loss | 0.101 | 0.821 | 8.1 times |
| 42 | FourRoom | length loss | 0.047 | 1.010 | 21.7 times |
| 43 | FourRoom | length loss | 0.033 | 1.470 | 45.2 times |
| 43 | FourRoom | no loss | 0.019 | 1.048 | 56.7 times |
| 44 | FourRoom | length loss | 0.061 | 2.099 | 34.3 times |
| 44 | FourRoom | no loss | 0.018 | 1.035 | 56.3 times |

Prediction (length-loss model): the error rises by at least 10% relative. It holds in every cell.
The predictor of the length-loss model uses the duration input. The predictor of the model without the loss uses it as well (no prediction was filed for that model).
The plain model does not react to its duration input: its mean error changes by less than 0.005 under the swap in every cell.

## D3a. Size of the Imagined Move with Length Input 2, by the Duration of the Encoded Segment

The table gives the mean of ||P(z_t, u, 2) - z_t||. The ratio is the mean at duration 3 divided by the mean at duration 1.

| Seed | Environment | Model | Duration 1 | Duration 2 | Duration 3 | Ratio 3 to 1 |
|---|---|---|---|---|---|---|
| 42 | AntMaze | plain | 11.16 | 11.30 | 10.41 | 0.933 |
| 42 | AntMaze | no loss | 10.92 | 10.69 | 10.36 | 0.949 |
| 42 | AntMaze | length loss | 11.92 | 10.50 | 9.68 | 0.813 |
| 43 | AntMaze | plain | 11.19 | 11.33 | 10.42 | 0.932 |
| 43 | AntMaze | no loss | 10.89 | 10.64 | 10.34 | 0.950 |
| 43 | AntMaze | length loss | 11.18 | 10.19 | 9.50 | 0.850 |
| 44 | AntMaze | plain | 11.77 | 13.46 | 12.92 | 1.098 |
| 44 | AntMaze | no loss | 11.23 | 11.67 | 11.49 | 1.023 |
| 44 | AntMaze | length loss | 11.28 | 10.15 | 10.10 | 0.895 |
| 42 | FourRoom | plain | 7.36 | 7.27 | 7.12 | 0.967 |
| 42 | FourRoom | length loss | 7.41 | 6.96 | 6.94 | 0.936 |
| 43 | FourRoom | plain | 7.35 | 7.28 | 7.14 | 0.972 |
| 43 | FourRoom | no loss | 7.17 | 7.20 | 7.13 | 0.995 |
| 43 | FourRoom | length loss | 6.89 | 7.03 | 7.42 | 1.076 |
| 44 | FourRoom | plain | 7.30 | 7.22 | 7.10 | 0.973 |
| 44 | FourRoom | no loss | 7.13 | 7.18 | 7.13 | 0.999 |
| 44 | FourRoom | length loss | 7.83 | 7.32 | 7.60 | 0.971 |

Prediction: the ratio with the length loss is at least 0.15 above the ratio without it.
- AntMaze, seed 43: fails (0.850 against 0.950, difference -0.100).
- AntMaze, seed 44: fails (0.895 against 1.023, difference -0.128).
- FourRoom, seed 43: fails (1.076 against 0.995, difference +0.081).
- FourRoom, seed 44: fails (0.971 against 0.999, difference -0.027).
- AntMaze, seed 42 (reported next to them): fails (0.813 against 0.949, difference -0.137).
In AntMaze, with the length input held at 2, a latent action that was encoded from a longer segment gives a smaller imagined move under the length loss, not a larger one.

## D3b. What the Planner Picks

Not measurable. I read the three kinds of planner logs that exist:
- results/diag/ambition_l2/*.jsonl (written under HJEPA_DIAG) hold summary statistics of the chosen latent actions (mean size, distance to the stored set), not the latent actions.
- The way-left logs (written under HJEPA_WPLOG) hold the encoded observation, the goal and the imagined waypoints, not the latent actions.
- The dumps written under HJEPA_DUMP hold the encoded observation and the goal only.
No planner run was launched.

## The Filed Rule

- Forward-model route: NOT SUPPORTED. D2 fails in both environments at both seeds, with the opposite sign.
- Farther-moves route: NOT SUPPORTED. D3a fails in both environments at both seeds, and D3b cannot be measured.
- Precondition: D1 fails in one cell of four (AntMaze, seed 44), so neither route would be claimed in any case.
- The forecast said that D1 holds, that D3a holds (about 0.7), that D2 is uncertain (about 0.4) and that D3b is about 0.5. D1 fails in one cell, D3a fails, D2 fails, and D3b is not measurable.

## How the Predictor Is Called

- Training calls the predictor on three consecutive segments with the conditioning action_embed(u) + dur_embed(l / d_max). I call it on one segment (one start state). I checked that this call equals the first position of the training call: the median relative difference is below 1e-6 for every model. The largest difference is about 2e-3 of the true move in AntMaze. In FourRoom the largest relative difference is large (about 400) on segments where the agent hardly moves, as the divisor is then near zero.
- The plain model does have a duration input. In training it always receives the constant 2 / 2 = 1.0. For the true durations 1, 2 and 3 I give it 0.5, 1.0 and 1.5. Its error with the constant input 1.0 for every segment is within 0.005 of the numbers above.
- The models with varied lengths receive 1/3, 2/3 and 1.

## Deviations and Readings

1. The filed text of D2 does not say how the error is averaged over segments. I use the sum of squared errors divided by the sum of squared true moves, per duration. I fixed this before I ran the test. The mean over segments of the per-segment ratio is not usable in FourRoom, as some segments have a true move near zero (the mean is of the order of 1e9). The median of the per-segment ratio is stored as the second reading and gives the same verdicts.
2. Before I fixed that choice, I had already seen a related number from the relative-distance runs: the median of the ratio of norms, per duration, for seeds 42, 43 and 44. Those numbers already showed the length-loss model slightly behind in AntMaze. The filing states that its author had not seen them.
3. D2 and D3a use all validation segments (both halves), as nothing is fitted.
4. In D2b the mean is taken over the three durations, and duration 2 is unchanged by the swap. The rise restricted to durations 1 and 3 is larger.
5. D1 is judged on both probes ((z_t, u) and u alone). Both give the same verdict in every cell.
6. D1 uses the numbers of the relative-distance runs (results.json, results_ts43.json, results_ts44.json). The duration job did not refit the probes.
7. A first smoke job failed on an index error in my check of the training call (a window that ran past the end of the cache). I corrected the bound of that check and resubmitted. No measured quantity was changed.

## Relative Distance at Seeds 43 and 44 (from results_ts43_44.md)

The rule of the relative-distance test gives SUPPORTED at seed 43 and at seed 44, through P1 and P2. P3 fails everywhere. Under the vector reading of M2, P2 fails everywhere and the rule would give "length only".

| Seed | Environment | Model | M1 linear | M1 MLP | M1 own head | M2 R^2 distance | M2 R^2 vector | M3 Spearman |
|---|---|---|---|---|---|---|---|---|
| 42 | AntMaze | plain | 0.372 | 0.395 | none | 0.355 | 0.639 | 0.652 |
| 42 | AntMaze | no loss | 0.336 | 0.400 | untrained | 0.394 | 0.656 | 0.675 |
| 42 | AntMaze | length loss | 0.998 | 0.998 | 0.970 | 0.439 | 0.682 | 0.584 |
| 43 | AntMaze | plain | 0.369 | 0.402 | none | 0.342 | 0.635 | 0.653 |
| 43 | AntMaze | no loss | 0.338 | 0.384 | untrained | 0.384 | 0.647 | 0.675 |
| 43 | AntMaze | length loss | 0.997 | 0.997 | 0.953 | 0.439 | 0.683 | 0.567 |
| 44 | AntMaze | plain | 0.429 | 0.503 | none | 0.342 | 0.620 | 0.513 |
| 44 | AntMaze | no loss | 0.468 | 0.522 | untrained | 0.364 | 0.650 | 0.660 |
| 44 | AntMaze | length loss | 0.997 | 0.996 | 0.875 | 0.453 | 0.685 | 0.558 |
| 43 | FourRoom | plain | 0.354 | 0.354 | none | 0.274 | 0.650 | 0.735 |
| 43 | FourRoom | no loss | 0.343 | 0.345 | untrained | 0.324 | 0.665 | 0.747 |
| 43 | FourRoom | length loss | 0.999 | 0.998 | 1.000 | 0.402 | 0.250 | 0.752 |
| 44 | FourRoom | plain | 0.351 | 0.356 | none | 0.176 | 0.637 | 0.736 |
| 44 | FourRoom | no loss | 0.332 | 0.342 | untrained | 0.218 | 0.656 | 0.751 |
| 44 | FourRoom | length loss | 0.997 | 0.981 | 1.000 | 0.398 | 0.284 | 0.678 |

| Seed | Environment | P1 (at least +0.15, at least 0.80) | P2 (at least +0.05) | P2, vector reading | P3 (at least +0.10) |
|---|---|---|---|---|---|
| 42 | AntMaze | +0.662, 0.998: holds | +0.044: fails | +0.026: fails | -0.092: fails |
| 43 | AntMaze | +0.659, 0.997: holds | +0.054: holds | +0.035: fails | -0.108: fails |
| 44 | AntMaze | +0.529, 0.997: holds | +0.088: holds | +0.035: fails | -0.103: fails |
| 43 | FourRoom | +0.656, 0.999: holds | +0.078: holds | -0.415: fails | +0.005: fails |
| 44 | FourRoom | +0.665, 0.997: holds | +0.180: holds | -0.372: fails | -0.073: fails |

Rule per seed: seed 42 not decidable (no FourRoom model without the loss); seed 43 SUPPORTED; seed 44 SUPPORTED.
