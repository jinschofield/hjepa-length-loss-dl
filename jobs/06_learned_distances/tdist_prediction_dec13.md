# In-model long-range temporal distance (tdist): pre-registration, Dec 13 2026

Written before any GPU run of the term. Weight W = 1.0 for every arm (calibration note at the end). The residual arms were added at the
user's request (Dec 13) before anything was submitted.

## Problem being targeted

The top-level planner's goal cost is the squared L2 distance between the imagined level-2 state and the encoded goal
(`JEPA.criterion`, MSE). Along real evaluation trips this distance saturates after 1-2 macro-steps: one macro-step before the
goal the planner still sees 0.71 (AntMaze, plain s42) / 0.65 (FourRoom, plain s42) of the start-to-goal latent distance while
0.21 / 0.16 of the real (xy) distance is left (`diag_farplan.py`, `geometry.to_goal_1` vs `xy_to_goal_1`;
`results/diag/farplan_{ant_a0,fourroom_f0}.json`). Every existing arm has the same curve (within 0.03). Adding a learned distance
(QRL) to the plain planner fixes success; this test asks whether the world model's OWN distance can be trained to be informative.

## The term (code: `h_jepa/train_l3.py`, `--tdist_weight`, default 0 = off; backup `train_l3.py.bak_tdist_dec13`)

- Pairs: for each step, 256 pairs (s_t, s_{t+k}) from the SAME cached training trajectory (level-1 cache stream). k in level-1 steps,
  drawn log-uniformly in [1, T-1] (T = trajectory length, 80 in both envs), t uniform where t+k fits. Positive pairs only: no
  negatives, no random pairs, no pairs across trajectories.
- d = ||E2(s_t) - E2(s_{t+k})||, E2 = the trained level's encoder (the planner's state). The planner ranks by d^2, so the order is the same.
- Loss: r = log d - log k - log s, with log s = batch mean of (log d - log k); loss = Huber_{0.5}(r).
- Prediction loss, SIGReg (weight 0.09 AntMaze / 0.18 FourRoom from the configs) and the length loss are unchanged. The term has its own
  random stream, so the main batch sequence equals the arm without the term.

Why this form:
1. Log-ratio, slope 1: the failure is a RATIO (share of distance left near the goal). Requiring log d = log k + const makes d(k)/d(K) = k/K
   at every range, which is exactly the diagonal of the farplan geometry curve. Log-uniform k weights every range (one macro-step to the whole
   trajectory) equally.
2. Closed-form scale instead of a learned parameter s: the least-squares s for the batch. A learned scalar at the trainer's lr 1e-5 would
   barely move in 360k steps. The scale is then free, and SIGReg keeps setting the global spread, so the term only shapes RELATIVE distances.
   It cannot collapse the space: SIGReg forbids it, and a constant d gives the maximal loss.
3. Two-sided Huber instead of a one-sided upper bound (QRL-style d <= k): with positive pairs only, an upper bound has no force that spreads far
   states apart except SIGReg; the two-sided form asks far trajectory pairs to be far. Huber (delta 0.5 in log units, i.e. a factor 1.65) limits
   the pull of trajectories that wander or loop (where time overestimates the true distance).
4. Known weakness, stated in advance: time along a trajectory is an upper bound of the true (shortest-path) distance; trajectories that are not
   near-geodesic teach a biased target. AntMaze/FourRoom training data are mostly goal-directed, so the bias should be small for k up to ~40.

Unit test (CPU, `tmp/bypass/tdist/test_tdist.py`, job 26500554, passed): pairs never cross trajectories; loss 0 for d = c*k at any c;
positive and with gradient for saturating d; gradient reaches only the encoder; 300 Adam steps of the term alone (lr 1e-4) on the trained
plain encoders move the val geometry toward the diagonal (median d(k)/d(k>=32): FourRoom k=2/4/8 0.44/0.72/0.91 -> 0.29/0.48/0.69;
AntMaze 0.45/0.42/0.42 -> 0.26/0.30/0.34; Spearman(d,k) 0.67 -> 0.76, 0.43 -> 0.58).

## Arms (training seed 42 only; exactly the configs/steps of the existing arms: 5 epochs x 71,875 steps, batch 128, lr 1e-5, frozen level 1)

| new arm (AntMaze; FourRoom prefixed `fourroom_`) | copy of | extra |
|---|---|---|
| `l2o_fixed2_tdW` | `l2o_fixed2` (plain, fixed length 2) | `--tdist_weight W` |
| `l2o_rand_uni_tdW` | `l2o_rand_uni` (length loss, lengths 1-3 uniform, dur weight 0.1) | `--tdist_weight W` |
| `l2o_fact_fixed2_resid_tdW` | `l2o_fact_fixed2_resid` (residual predictor, `--factored_mode resid --factored_lambda 0`, fixed length 2) | `--tdist_weight W` |
| `l2o_fact_uni_resid_tdW` | `l2o_fact_uni_resid` (length loss + residual) | `--tdist_weight W` |

Names with W = 1.0: suffix `_td1` (e.g. `l2o_fixed2_td1`, `fourroom_l2o_fact_uni_resid_td1`). All four arms of one env train as four processes on one GPU (`tmp/bypass/tdist/pack_train_multi.sbatch`).

Evaluation exactly as the baselines: `_fd2` twins (length input held at 2, `make_forced_dur.py`), planner seeds 42/43/44, 50 tasks each,
GPU (`pack_eval.sbatch`). Normal goals: `ant_l2_seg`, `fourroom_l2_seg`. Far goals: `ant_l2_seg_d5` (5 cells); FourRoom 3 doors = the
`cpu_c3` setting (`fourroom_l2_seg` + `load_eval_trajs_path=assets/eval_trajs/fourroom_far/fourroom_tp35_cross3_goal115_n50_d1.pt`,
`eval.goal_offset_steps=92`, `eval.eval_budget=322`), run on GPU here (the baselines ran it on CPU; note when comparing).
Geometry: `diag_farplan.py` on the new arms (CPU).

## Baselines (training seed 42, mean of planner seeds 42/43/44, 50 tasks each)

| | AntMaze normal | FourRoom normal | AntMaze 5 cells | FourRoom 3 doors |
|---|---|---|---|---|
| plain (`l2o_fixed2`) | 42.0 (50/38/38) | 67.3 (64/68/70) | 8.7 | 1.3 |
| plain + QRL head (Bursting) | 82.7 | 100 | 68.7 | 45.3 |
| length loss (`l2o_rand_uni`) | 51.3 (48/52/54) | 98.0 | 4.7 | 0.7 |
| residual (`l2o_fact_fixed2_resid`) | 51.3 (46/52/56) | 98.6 (p44 100 on 50; p42 97.9 on 48, p43 97.8 on 46 tasks, runs incomplete) | 5.3 (6/4/6) | 24.0 (22/28/22) |
| length loss + residual (`l2o_fact_uni_resid`) | 72.7 (80/66/72) | 100 | 28.7 (32/30/24) | 68.0 (74/60/70) |

## Predictions

(i) Diagnostic. For plain+tdist, the farplan geometry moves toward the diagonal: `to_goal_1` <= 0.45 in BOTH envs (plain 0.71 / 0.65; the xy
share is 0.21 / 0.16), and `to_goal_k` increases with k (to_goal_2 <= 0.80). Same expected for length loss+tdist.
   - Partial: 0.45 < to_goal_1 <= 0.60. Fail: to_goal_1 > 0.60 (term did not shape the planner's metric at this weight).
   - Training side (logged every epoch): val `tdv_ratio_k2` and `tdv_ratio_k8` well below the plain arm's (see calibration note), val pred
     loss no more than 25% above the matching arm without the term.

(ii) Success, normal goals (3 planner seeds pooled, 150 episodes; binomial SE about 4 points; training-seed spread in AntMaze is much larger,
so this is a screening result at one training seed):
   - plain+tdist HELPS if >= plain + 10 (AntMaze >= 52.0, FourRoom >= 77.3). Reaches QRL if within 5 points (AntMaze >= 77.7, FourRoom >= 95).
     I predict: helps in both envs; AntMaze between the length loss and QRL (55-75); FourRoom >= 90.
   - length loss+tdist: helps if >= length loss + 10 in AntMaze (>= 61.3); FourRoom is at ceiling (98), must not drop below 90.

(iii) Success, far goals:
   - plain+tdist: AntMaze 5 cells helps if >= 20 (plain 8.7), QRL-level if >= 55; FourRoom 3 doors helps if >= 15 (plain 1.3),
     QRL-level if >= 40. I predict helps in both (the far regime is where a saturating distance hurts most).
   - length loss+tdist: same thresholds against 4.7 / 0.7.

(iv) Residual arms (same rules: helps = +10 normal; far helps = AntMaze >= base + 10, FourRoom >= base + 15):
   - residual+tdist vs residual: AntMaze normal helps if >= 61.3; FourRoom is at ceiling (98.6), must stay >= 90; far AntMaze helps if
     >= 15.3, FourRoom 3 doors helps if >= 39.0.
   - length loss+residual+tdist vs length loss+residual: AntMaze normal helps if >= 82.7 (ceiling-limited; QRL level); FourRoom must stay
     >= 90; far AntMaze helps if >= 38.7, FourRoom 3 doors helps if >= 83.0.
   - Prediction: the term adds most where the base has no workaround (plain, residual); smaller or no gain on top of length loss + residual,
     whose far-goal numbers already exceed QRL in FourRoom.

What refutes:
- R1 (main claim "the in-model distance can be fixed with positive pairs + SIGReg and that fixes planning"): the geometry passes (i)
  (to_goal_1 <= 0.45) but plain+tdist gains < +5 on normal goals in both envs and far goals stay < 15. Then a flat latent distance is
  not the binding problem for the planner once the encoder metric is fixed (or the predictor does not carry the metric into imagination);
  check with the planner's imagined-end geometry (farplan `plan` lat_left vs xy_left).
- R2 (method failure, not a refutation of the mechanism): geometry fails (i) (to_goal_1 > 0.60). Then the next step is one higher weight
  (x10), reported before running.
- R3 (harm): val pred loss > 1.25x the matching arm, or normal-goal success drops by > 10 in any arm: the term fights the dynamics model.

Budget: about 40 Torch GPU-h; report before spending more.

## Calibration note (CPU, before submission)

- CPU training smoke (`tmp/bypass/tdist/cpu_train_smoke.sbatch`, job 26500560, residual + random lengths, FourRoom, 300 steps, weights
  0.1 and 1.0): runs, logs td_* every log step and tdv_* every epoch; no crash. 300 steps at lr <= 1e-5 do not move anything (too short to
  calibrate).
- Encoder-gradient norms at the trained plain fixed2 checkpoints (`tmp/bypass/tdist/gradcal.py`, job 26500660; term unweighted,
  SIGReg with its config weight): FourRoom pred 0.088, SIGReg 1.15, tdist 0.052; AntMaze pred 0.31, SIGReg 0.48, tdist 0.069.
  At weight 0.1 the term's gradient would be 0.5-1.5% of SIGReg's and 2-6% of the prediction loss's: likely too weak (outcome R2).
  At weight 1.0 it is 5-14% of SIGReg's and 22-59% of the prediction loss's: strong enough to shape relative distances, still below the
  anti-collapse term. Chosen: W = 1.0. Guard: R3 (val pred <= 1.25x the matching arm).
- Plain-model val geometry on the term's own measure (median d(k)/d(k>=32), k in level-1 steps): FourRoom k=2/4/8 = 0.44/0.72/0.91,
  AntMaze 0.45/0.42/0.42 (Spearman(d,k) 0.67 / 0.43). The trained arms' `tdv_*` are compared against these (and the matching arms
  re-measured with TDIST_VAL=1 if needed).
