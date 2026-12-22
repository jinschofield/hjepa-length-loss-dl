# DROID 2x2 at six training seeds: pre-registration (written 2026-12-14, before any new result)

## Question
On DROID (level 2 trained alone on the frozen authors' level 1, inverse-dynamics recipe always on:
--idm_coeff 50 --action_sigreg_coeff 0.005), does the length loss (random segment lengths 2-4, uniform),
the residual predictor (--factored_lambda 0 --factored_mode resid), or both, lower the open-loop
end distance against the plain arm (fixed length 3)?

## Arms (2x2)
| arm | length | residual | name |
|---|---|---|---|
| plain | fixed 3 | no | droid_l2o_fixed3_idm |
| length loss | uniform 2-4 | no | droid_l2o_rand_uni_idm |
| residual | fixed 3 | yes | droid_l2o_fact_fixed3_resid_idm (NEW) |
| both | uniform 2-4 | yes | droid_l2o_fact_uni_resid_idm |

- Training seeds: 42, 43, 44 (exist for three arms; new for residual) and 45, 46, 47 (new for all four).
- Evaluation: fd3 twin, config droid_l2, 16 curated clips, planner seeds 1, 2, 3.
- Metric: ate/end_distance (first column of eval.csv). Lower is better.
- Unit of replication: the training seed. One number per (arm, training seed) = mean over 3 planner seeds x 16 clips.

## Existing numbers (3 seeds, per-training-seed means)
- plain: 3.005, 3.163, 2.795 (mean 2.988, SD 0.185)
- length loss: 2.909, 2.928, 2.928 (mean 2.922, SD 0.011)
- both: 2.829, 2.827, 2.996 (mean 2.884, SD 0.097)
- (lam0, not in the 2x2: 2.871, 2.891, 2.702)
- Paired difference length loss - plain by seed: -0.096, -0.235, +0.133 (SD 0.19).
- With n = 6 and a paired SD near 0.19, the 95% paired t half-width is about 2.571 x 0.19 / sqrt(6) = 0.20.

## Decision rule (primary)
1. For each arm A and training seed s: d(A, s) = mean_end_distance(A, s) - mean_end_distance(plain, s).
   Pairing by training seed: the same TRAIN_SEED gives the same initialisation and data order.
   Planner noise is matched exactly: every clip k plans with planner seed + k for every model.
2. Report the mean of d over the 6 seeds and its 95% paired t interval (t_{0.975,5} = 2.571).
3. An arm is REALLY better than plain if the interval lies entirely below 0 AND the mean improvement
   is at least 0.10 (about 3% of 3.0). Really worse: interval entirely above 0 and mean >= 0.10.
   Otherwise: no difference established.
4. 2x2 contrasts per training seed (same interval rule): length-loss main effect
   ((length + both) - (plain + residual)) / 2, residual main effect ((residual + both) - (plain + length)) / 2,
   and interaction (both - length - residual + plain).
5. Arm means are also reported with a 95% t interval over the 6 training seeds (unpaired).

## Secondary (descriptive only)
- Clip-level pairing: per (clip, planner seed) cell, mean over the 6 training seeds; paired difference
  vs plain over the 48 cells; report the fraction of cells where the arm wins. This removes clip
  difficulty but ignores training-seed variance, so it does not decide the verdict.
- Per-clip end distance is recomputed from ep_k/actions.pt with droid_eval.clip_metrics (CPU job).

## Code-drift check
train_l3.py and hierarchical_solver.py were edited on 2026-12-13 after the existing seeds were trained
and evaluated. Before pooling old and new evaluations, re-evaluate droid_l2o_fixed3_idm (seed 42) and
droid_l2o_fact_uni_resid_idm (seed 42), planner seeds 1-3, into droid_l2_recheck. If any recheck differs
from the stored eval.csv by more than 0.01, the old seeds 42-44 are re-evaluated with the current code
before pooling. (Training drift cannot be checked cheaply; it is noted as a caveat.)

## Prediction
- No arm will be established as better than plain at six seeds: all three paired intervals will include 0.
- Residual only: within 0.10 of plain.
- The plain arm will keep the largest training-seed spread.
- Point estimates: length loss -0.05, residual -0.05, both -0.10 relative to plain.
