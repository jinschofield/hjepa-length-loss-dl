# Pre-registration: stitched positives (written Dec 16 2026, before any mining, training or evaluation result)

Goal (user): recover QRL's stitching at far goals WITHOUT negatives. A goal distance is learned from positive pairs only. Cross-episode
positive pairs come from nearest neighbours in the frozen world-model latent, not from contrastive negatives.
Framing (user, added before any run): the WORLD MODEL selects the stitched positives. Its level-2 latent decides which states of
different episodes are the same place.

Status when this file was written: code written (`/scratch/js16012/tmp/bypass/stitchpos/`), nothing run except a cache inspection
(shapes only: 25000 training episodes x 80 level-1 steps, 384-d level-2 latent; job 26863197). No neighbour statistic seen.

## Setup (same as podist_prediction_dec13.md unless stated)

- Frozen PLAIN H-JEPA, training seed 42, AntMaze `l2o_fixed2`; planner twin `l2o_fixed2_fd2`; DISTCOST hook unchanged (weight 1, POW 2).
- Data: level-2 latents of the TRAINING split only (`l3cache/dist_ant_s42_l2z_train.pt`). Validation split only for scoring.
  Evaluation trajectories are never read by mining or training.
- Head: the podreg head unchanged (encoder MLP (512, 512) -> 128, projector (512,) -> 2048, IQE 64 x 32 maxmean, Adam 1e-4, batch 1024,
  3e5 steps, seed 42). This head IS the IQE quasimetric head, so there is no separate IQE variant.
- Time unit: 1 macro-step = 2 level-1 steps.

## Method

1. Mining (`mine_pairs.py`). Anchors = every training state at even level-1 step. For each anchor, the 4 nearest states (Euclidean, raw
   latent) among all states of OTHER training episodes.
   - Threshold rule: tau = a quantile of the within-episode 1-macro-step distance ||z_t - z_{t+2}|| in the same space.
     Two thresholds: **q50** (median) and **q90**. A neighbour pair is kept when its distance <= tau.
   - Reading of the rule: a kept neighbour is no further (in latent) than a typical (q50) or a long (q90) single macro-step.
2. Stitched positives. For a kept pair (a in episode A, b in episode B), both directions used:
   x = A[t_a - 2 k1], y = B[t_b + 2 k2], k1 uniform on {0..steps before a}, k2 uniform on {0..steps after b},
   target = k1 + k2 + 1 (neighbour cost = 1 macro-step, fixed).
3. Batch = 50% within-episode positives (podreg's sampler) + 50% stitched positives.
4. Loss. Targets are upper bounds on the shortest time (up to the neighbour jump).
   - **V1 `reg`**: Huber(d - target), delta 1 (podreg's loss) on all pairs.
   - **V2 `exp`**: asymmetric Huber on all pairs, weight 2(1 - tau_e) where d > target, 2 tau_e where d < target, tau_e = 0.2
     (low expectile near zero error, low quantile for large errors), so short targets win.
   - No negatives. No push-apart term. No random pair in any loss except control (c) below, where random pairs are POSITIVES.

## Runs (training seed 42 only; planner seeds 42/43/44; 50 tasks each)

Main (neighbours in the level-2 latent): `sp_reg_q50`, `sp_reg_q90`, `sp_exp_q50`, `sp_exp_q90`.
Loss ablation: `podexp` = V2 loss, within-episode pairs only (no stitched pair). Separates the loss from the stitching.

Neighbour-source controls (user). Only for the BEST main variant = highest AntMaze far (antd5) mean; tie -> higher normal-goal mean:
- (a) level-2 world-model latent = the main variant.
- (b) `_l1`: neighbours in the level-1 encoder output (`l1_train.pt` `emb`, 384-d, the level-2 encoder's input). Rate matched: the M
  closest neighbour pairs in that space, M = pair count of (a). The own-quantile count is also logged.
  Caveat stated now: level 1 is also a learned JEPA encoder. (b) tests "level-2 latent vs its input features", not "model vs no model".
  Optional (b2) `_pix`: 16x16x3 average-pooled pixels, same rate matching. Run only if the CPU extraction from the h5 finishes in < 2 h.
- (c) `_rand`: the same anchors as (a), partner = a uniformly random state of another episode (wrong-neighbour control, same pair count,
  same target rule).
Neighbour quality (logging only; xy never selects pairs): true xy distance and maze geodesic (grid from training xy) between matched
states, per source and threshold, beside within-episode 1-macro-step pairs and random cross-episode pairs.

Evaluation order (to keep GPU use modest): AntMaze far (`ant_l2_seg_d5`) for all 5 heads first. AntMaze normal (`ant_l2_seg`) for all 5.
Controls: far and normal.

## References (training seed 42, planner seeds 42/43/44)

| cell | plain | podreg | podsig | QRL (Bursting) | QRL (Torch) |
|---|---|---|---|---|---|
| AntMaze normal | 42.0 | 74.7 | 54.0 | 82.7 | 85.3 |
| AntMaze far, 5 cells | 8.7 | 26.7 | 4.7 | 68.7 | - |

## Pass rule (filed)

A variant PASSES when, as the mean over planner seeds 42/43/44: AntMaze far (antd5) >= 58.7 AND AntMaze normal >= 77.7.
(The thresholds of podist_table.txt.) Binomial SE is about 4 points per cell mean.
- If a variant passes, then and only then: FourRoom normal + far (3 doors) and AntMaze 6 / 7 cells for that variant. Reported.
- No in-model version is started without asking.
- Partial labels (not a pass): "stitching gain" = antd5 >= 26.7 + 12 = 38.7 (3 SE above podreg) for a stitched variant;
  "no gain" = antd5 < 38.7.
- World-model-selects claim holds when (a) - (c) >= 12 points on antd5 AND (a) - (b) >= 12 points. (a) ~ (b) (within 12): the level-2
  latent is not needed, level-1 features select equally well. (a) ~ (c): neighbour choice does not matter (the gain, if any, is not
  stitching).
- Thin-data rule: if a threshold keeps pairs for < 1% of anchors, I report "threshold too tight"; the head is still trained and reported.
  I add no third threshold without asking.

## Diagnostics reported

- As podist_table: Spearman(head, true macro-steps) within validation episodes, d_by_k, flatness share (N = 8).
- Cross-episode check (`crosscheck.py`): pairs of states from DIFFERENT validation episodes; truth = maze geodesic between true xy.
  Spearman(head, geodesic), AUC(geodesic <= 2 vs >= 8), mean head distance by geodesic bin; for podreg, QRL, every new head, and the
  planner's squared latent distance.

## Predictions (mine, before any result)

- Neighbour quality: level-2 q50 pairs are close in xy (median xy distance < 1 unit, less than one within-episode macro-step move);
  q90 pairs slightly worse; I expect pairs for 10-60% of anchors at q50. Uncertain: the 384-d latent also codes body pose, so
  different-episode states at one place may be further apart than one step, and q50 may be thin.
- `sp_reg_*` (V1): antd5 30-45. MSE averages the stitched upper bounds with nothing choosing the short ones: small gain over podreg.
- `sp_exp_*` (V2): antd5 35-55, normal 70-80. My best guess is BELOW the pass rule (58.7): single stitches extend the range to two
  episodes, but 5 cells need accurate far distances and the IQE must compose them. Probability of a pass: about 20%.
- `podexp`: about podreg (antd5 20-32): the loss alone does not stitch.
- (c) random: antd5 <= 15 and normal well below podreg (random positives flatten the cross-episode distance).
- (b) level 1: between (c) and (a); I expect within 12 points of (a) (level-1 features already code place), i.e. I do NOT expect the
  strong world-model-selects claim to hold.
- Cross-episode check: stitched heads raise Spearman(head, geodesic) over podreg; QRL stays highest.

## Caveats stated now

- Hindsight relabelling: these heads use later states of the same or of stitched training episodes as goals. Only positives.
- The stitched target is an upper bound only if the two matched states are the same place; a wrong neighbour gives a too-SHORT target,
  and the low-expectile loss prefers short targets. So V2 is the variant most hurt by bad neighbours.
- One training seed. Planner-seed spread only.
- QRL reference for far goals is from Cloud Bursting (A100); our runs are on Torch L40S.

## Compute

Account torch_pr_1492_general, l40s_public, --requeue with resume. At most 4 GPUs at once, 3 processes per GPU.
Plan: mining + 5 heads on 2 GPUs; 10 evaluation jobs (1 GPU, 3 planner seeds each); controls: 2-3 heads on 1 GPU + 4-6 evaluation jobs.
Estimate 45-55 GPU-hours. CPU smoke test first.

## Amendment 1 (Dec 16, after the CPU smoke test, before any GPU mining, training or evaluation)

What I saw: the CPU smoke test (job 26866617) mined a 300-episode subset of the training split. Its log showed neighbour statistics:
level-2 nearest cross-episode neighbour at median xy distance 0.13 units (a within-episode macro-step moves 0.51); q50 kept 46361 and
q90 kept 46865 of the 48000 candidate pairs (4 neighbours x 12000 anchors). The data are dense, so the two registered thresholds keep
almost the same pair set, and the full split (83x more states) will be denser. The binding limit is "4 nearest neighbours", not tau.

Change (to avoid two near-duplicate heads and about 13 GPU-hours):
- Mining reports q10, q50 and q90.
- The main threshold stays **q50**. The second threshold becomes the tighter **q10** instead of q90.
- A second-threshold head is trained only if its pair count differs from q50's by more than 5% on the full split (pair sets are nested).
  Otherwise I report "thresholds indistinguishable on this data" with the counts, and train q50 only: `sp_reg_q50`, `sp_exp_q50`, `podexp`.
- Nothing else changes (pass rule, losses, controls, predictions). My neighbour-quality prediction above was written before this smoke.

## Addendum 2 (Dec 17, user request; written before any R1/R2 head is trained)

State when written: main heads `sp_reg_q50`, `sp_exp_q50`, `podexp` are trained; their evaluations (job 26878415) are running. I have
NOT read any evaluation result, validation metric or cross-episode check of them. Full-split mining is known: 4.0M level-2 pairs,
median xy distance of matched states 0.09 units, q10 vs q50 pair counts 0.65% apart -> thresholds indistinguishable, q50 only.

Request: stitched positives with a NON-CONTRASTIVE REGULARISER in place of negatives (user wrote "SVReg"; read as SIGReg, with
VICReg variance/covariance as the alternative reading). Both are run.

Reference stated now: upper bound + SIGReg WITHOUT stitching = `podsig`: AntMaze normal 54.0, far (5 cells) 4.7; its distance was flat
(d_by_k 1.0 at 1 macro-step -> 3.6 at 32).

Form (podsig's, unchanged except the pairs and the regulariser; `train_stitch_reg.py`):
minimise w x REG(embedding) subject to E[relu(d(x, y) - target)^2] <= eps^2 (eps 0.25, Lagrange multiplier as QRL/podsig, lr 1e-2),
d = c x IQE with podsig's fixed constant c (two independent N(0, I) embeddings sit at 80 macro-steps). Head = podsig's (IQE 64 x 32).
Pairs = 50% within-episode (target k) + 50% stitched level-2 q50 pairs (target k1 + k2 + 1): the only stitched-pair setting there is.
REG acts on the 2048-d IQE input embedding of all pair starts and ends (batch 2048). No negatives, no push-apart on pairs.

- **R1 `sp_sig_w1`**: REG = SIGReg (Epps-Pulley sketch copied from H-JEPA `h_jepa/loss.py`, 17 knots, 1024 slices), w = 1 (podsig's convention).
- **R1 `sp_sig_w10`**: the same, w = 10.
  Stated now: in a constrained form the multiplier adapts, so at the fixed point w should matter little; w changes the path, not the optimum.
- **R2 `sp_vic`**: REG = VICReg variance + covariance (Bardes et al. 2022 coefficients): 25 x mean_j relu(1 - sqrt(Var_j + 1e-4))
  + 1 x sum_{i != j} Cov_ij^2 / D, w = 1. No invariance term (the pairs are not pulled together; they only carry the upper bound).
- Controls on within-episode pairs only: SIGReg = `podsig` (exists). VICReg = **`podvic`** (new).

Protocol: training seed 42; AntMaze normal + far 5 cells; planner seeds 42/43/44; SAME pass rule (far >= 58.7 AND normal >= 77.7).
Reported in the same table with d_by_k (does the regulariser keep far states far?) and the cross-episode check.
"Regulariser keeps far states far" check (filed): validation d at 32 macro-steps >= 8 x d at 1 macro-step (podsig had 3.6x, podreg 8.9x).

Predictions (mine, before results):
- `sp_sig_w1`: better than podsig because stitched upper bounds do not push anything apart but SIGReg now sees the same batch; I expect
  the distance still flattens: normal 50-65, far 5-20. FAIL of the pass rule. `sp_sig_w10`: within 8 points of w1 in both cells.
- `sp_vic`, `podvic`: VICReg's hinge is satisfied at std 1 and then gives no outward pressure; an upper-bound-only constraint then
  leaves far distances undetermined. Normal 45-65, far < 20. FAIL. Probability that any R variant passes: about 10%.
- Mechanism claim I expect: an upper bound plus a marginal-distribution regulariser does not order far pairs; stitching supplies more
  upper bounds, not a lower bound. Regression to the stitched targets (`sp_reg`, `sp_exp`) is the form that sets far distances.

Compute: 4 more heads on ONE GPU (4 small processes; 3 per GPU was the guide, memory allows 4) + 8 evaluation jobs, about 22 GPU-hours.
Still at most 4 GPUs at once for this experiment (the running evaluation array is throttled to make room).

## Addendum 3 (Dec 17, correction from the author; written before any R1/R2/R3 head is trained)

State when written: as Addendum 2 (no main result read). The R1/R2 jobs were queued, not started; the CPU smoke test of their trainer
was pending. I re-queue them together with R3 on one GPU.

Correction: "SVReg" = sliced variance regularisation (Ren, Wang, Hoang, Kuang, LeCun, arXiv 2611.35007, "The Content-Geometry Tradeoff
in World Models", Eq. 1): R(z) = E_u[max(0, 1 - std_t(z_t . u))^2], u uniform on the unit sphere, std over the batch sample. A one-sided
variance floor along random slices. No negatives.

- **R3 `sp_sv_w1`, `sp_sv_w10`**: the Addendum-2 form (podsig's head and constrained upper bound, 50% within-episode + 50% stitched level-2
  q50 pairs) with REG = SVReg on the 2048-d IQE input embedding of all pair starts and ends (batch 2048), weight w = 1 and w = 10.
  1024 fresh random unit directions per step (Gaussian draws, normalised).
- Control without stitching: **`podsv`** = SVReg w = 1, within-episode positives only.
- R1 (SIGReg: `sp_sig_w1`, `sp_sig_w10`) and R2 (VICReg: `sp_vic`, `podvic`) are kept as filed in Addendum 2.
- Same protocol, same pass rule, same "keeps far states far" check (validation d(32) >= 8 x d(1)), same table with d_by_k.

Predictions (mine, before results):
- SVReg is a floor only: once every slice has std >= 1 its gradient is zero. With d = c x IQE and c set for N(0, I) embeddings, a floor at
  std 1 permits far states to sit far but does not order them. I expect `sp_sv_*` close to `sp_vic`: normal 45-65, far < 20; FAIL.
  `sp_sv_w10` within 8 points of `sp_sv_w1`. `podsv` within 8 points of `sp_sv_w1` on normal goals and <= it on far goals.
- Ranking guess on far goals: regression heads (`sp_exp`, `sp_reg`) > any R variant.

Compute: 7 heads (R1 x 2, R2 x 2, R3 x 3) as 7 small processes on ONE GPU (about 3 GB each), then 14 evaluation jobs, about 38 GPU-hours.
Cap unchanged: at most 4 GPUs at once for this experiment.

## Addendum 4 (Dec 17): R3 dropped at the author's request, before any result

SVReg was deprioritised by the author. R3 (`sp_sv_w1`, `sp_sv_w10`) and its control (`podsv`) are dropped. Their three trainer processes
were stopped about 3 minutes after the packed job 26889001 started (no head saved, no metric read, partial files removed). Their six
evaluation tasks (26889002_1, _2, _3, _8, _9, _10) were cancelled before start. No R3 number exists.
R1 (`sp_sig_w1`, `sp_sig_w10`) and R2 (`sp_vic`, `podvic`) were already training in the same job and are kept as filed in Addendum 2.
No new R variant is submitted. The main variants and the neighbour-source controls keep priority for GPUs.
State of knowledge when written: still no main evaluation result read.

## Addendum 5 (Dec 17): new hypothesis from the author, filed before any of its results exist

**Hypothesis (user): "stitched positives beat QRL in high-dimensional / messy environments."**
State when written: no main AntMaze evaluation result read yet (array 26878415 running). Nothing of T1-T3 is run. T1-T3 start after
the main AntMaze results; they do not delay them. Same cap: at most 4 GPUs at once for this experiment.
Compared heads everywhere: the BEST stitched variant of the main experiment (rule of this file: highest antd5 mean) vs podreg vs QRL,
same head sizes (IQE 64 x 32 on a (512, 512) -> 128 -> 2048 MLP), same number of updates, training seed 42.

### T1. Controlled dimension / mess axis in AntMaze (planner success measurable)

- Head input = [frozen level-2 latent (384-d), nuisance]. Total input dimension: 384 (clean; the AntMaze level-2 latent is 384-d, so
  there is no 192 setting), 768, 1536. Every nuisance dimension has std = the mean per-dimension std of the latent (training split).
- Two nuisance kinds:
  - (a) `gauss`: i.i.d. N(0, sd^2) per state and dimension. In the data: ONE fixed draw per recorded state (seeded; train and validation
    use different seeds), as a recorded messy observation.
  - (b) `walk`: per episode, a stationary AR(1) walk unrelated to the state: w_0 ~ N(0, sd^2), w_{t+1} = 0.95 w_t + sqrt(1 - 0.95^2) sd eps,
    one step per level-1 step, independent across episodes and dimensions.
- Heads per (dimension, kind): QRL, podreg, stitched with neighbours mined in the SAME augmented input (`fair`), stitched with neighbours
  mined in the clean level-2 latent (`wmfilter` = "the world model filters the mess"; pairs = the main experiment's). Both labelled.
  Mining rule unchanged (4 nearest cross-episode neighbours, tau = q50 of the 1-macro-step distance in the mined space).
  QRL's random goals and all pair members carry their own recorded nuisance.
- Ranking diagnostics for all dimensions and both kinds: within-episode Spearman(head, steps) and cross-episode Spearman / far-only
  Spearman (geodesic >= 8) / AUC vs maze geodesic (validation split, `crosscheck.py` with the validation nuisance). Neighbour quality
  (xy distance of matched states) for every mined space.
- Planner success (normal + 5 cells, planner seeds 42/43/44): only clean (384, existing rows) and `gauss` 1536, to bound cost.
  - Planning-time nuisance: a wrapper library given to the DISTCOST hook (`DISTCOST_LIB`; H-JEPA code unchanged) appends to EVERY state
    the head sees (plan ends, start, goal) a fresh N(0, sd^2) draw from a generator seeded once per process (seed = 1000 + planner seed).
    So the noise is i.i.d. per state evaluation, deterministic given the seed. The head's gradient to the latent part is untouched.
  - The `walk` kind is ill-defined at planning time (an imagined future state has no recorded distractor phase and the hook has no
    clock), so `walk` gets ranking diagnostics only. Stated now.
  - Clean QRL far-goal reference is the Bursting number (68.7); the Torch QRL head (normal 85.3) has no far-goal run. I add that one
    run (QRL Torch, antd5, clean) so the clean end is same-cluster.

### T2. DROID (offline ranking; no success)

- Views of /scratch/js16012/baselines/distance_droid: pca16, pca64, full, hist4, nuis1536. Stitched head (best variant's loss) trained
  with that code's budget (50,000 updates, batch 1024, seed 42), neighbours from the DROID level-2 latent (`cache/droid_l2w1_train.pt`),
  training episodes only, same mining rule in level-1-step units.
- Reported beside the existing qrl / podreg rows: goal-anchored time-to-goal Spearman (all, long window) and cross-episode AUC (xAUC).
- Neighbour-quality proxy (no position truth): share of matched pairs from the same lab / scene where the cache holds that metadata
  (if it does not, I say so), and agreement of time-to-episode-end of the two matched states (Spearman and median absolute difference).
- I read the DROID agent's files (tmp/bypass/droid16) only; I touch none of its jobs (d16_*).

### T3. Scene

- If the baseline-matrix agent's Scene caches and heads exist (bm16_*; read only): train the stitched head on the Scene plain-model
  level-2 cache (same mining rule), evaluate at 80 steps, and at 160 steps if those task files exist, beside that agent's QRL and podreg
  Scene rows, same evaluation script and seeds as those rows.

### Rule (filed)

- Per setting, D = stitched - QRL (success; far-window ranking where no success exists: T1 far-only cross-episode Spearman, T2 long-window
  anchored Spearman).
- **SUPPORTED** for a setting: D > 0 beyond planner-seed spread at the high-dimension / messy end (success: mean difference > 2 x the
  larger standard error of the two 3-seed means, and >= 8 points; ranking, one head seed: difference >= 0.05) AND D grows from the clean
  end to the messy end. **REFUTED**: QRL ahead (D < 0 by the same margins) at the messy end. Otherwise **UNDECIDED**.
- T1 verdict uses the `fair` stitched head (neighbours in the same messy input). `wmfilter` is reported separately: if only `wmfilter`
  beats QRL, the statement is "stitched positives beat QRL when a clean world-model latent selects the pairs", not the hypothesis as stated.
- T2: messy end = full / hist4 / nuis1536; clean end = pca16. T3: one setting, no axis; reported as a point, growth clause not testable.

### Main risk (stated now)

Neighbour quality may itself degrade with mess: with 1152 noise dimensions the Euclidean nearest neighbour is mostly decided by noise,
so `fair` pairs may join different places. Wrong neighbours give too-short targets, and the stitched loss cannot repair that (no
negatives). T1's two neighbour sources separate this: `wmfilter` high and `fair` low = the method needs a clean latent to pick pairs.
QRL's random-pair push does not depend on neighbours, but its 1-step constraint and push must be fitted through the same noisy input.

### Predictions (mine)

- T1 `gauss`: all heads lose with dimension. podreg loses least on within-episode ranking (regression averages noise). `fair` neighbour
  quality collapses at 1536 (median xy distance of matched states > 2 units vs 0.09 clean); `fair` far-goal success <= podreg's.
  QRL at 1536: I expect it to stay ahead of `fair` on far goals (REFUTED for the hypothesis as stated), while `wmfilter` stays within
  10 points of its clean value. `walk`: the distractor is near-constant within an episode, so augmented neighbours match episodes at
  the same walk phase, not places; `fair` degrades more than under `gauss`; within-episode podreg barely changes.
- T2: stitched >= podreg on xAUC (cross-episode pairs help separation), anchored Spearman about podreg's; stitched > QRL on anchored
  Spearman at full / hist4 / nuis1536 by >= 0.05 (SUPPORTED on ranking, as podreg already is), QRL still ahead on xAUC.
- T3: no strong prior; Scene heads were near plain in earlier runs. Guess |D| < 8 points (UNDECIDED).

### Cost estimate

T1: 16 heads (about 6 GPU-h) + 4 minings + 9 evaluation jobs (about 24 GPU-h). T2: 5 small heads (about 2 GPU-h). T3: 1 head + 2-4
evaluation jobs (unknown length, estimate 6-10 GPU-h). I report actual use.

## Addendum 6 (Dec 17): the best stitched head on OUR model (residual + variable length), filed before any of its results

State when written: main plain-model results are now read (seed 42): `sp_exp_q50` normal 79.3 (84/76/78), far 61.3 (56/66/62) = PASS of
the filed rule; `sp_reg_q50` 76.7 / 45.3 = fail; `podexp` far 54.0 (62/58/42), normal still running. Nothing on our model is run.

Request (user): all rows so far are on the plain twin `l2o_fixed2` (fixed length 2). Add the row on our model `l2o_fact_uni_resid`
(residual + random lengths d_min 1 / d_max 3, training seed 42) + a stitched-positive head, beside the same model + QRL head.
- Cache: the level-2 latent cache of that model already built for its QRL / T2G heads (`l3cache/t2g_l2o_fact_uni_resid_l2z_{train,val}.pt`,
  read only; window-1 latent at EVERY level-1 step, as the plain cache).
- Neighbours mined in THAT model's latent (same rule: 4 nearest cross-episode neighbours, tau = q50 of the 1-macro-step distance).
- Heads: `sp_exp_q50` and `podexp` (its no-stitching control), same sizes, steps, seed. Planner = `l2o_fact_uni_resid_fd2`, normal
  (`ant_l2_seg`) and 5 cells (`ant_l2_seg_d5`), planner seeds 42/43/44, 50 tasks. DISTCOST settings as the plain rows (weight 1, POW 2, added).
- How elapsed steps k are counted: exactly as for the plain-model heads. The cache holds one latent per level-1 step; k = (number of
  level-1 steps between the two states) / 2, i.e. units of 2 level-1 steps = 10 environment steps. It does NOT count level-2 moves, so the
  model's variable segment lengths do not enter the regression target.
- References: residual + length loss, no head: 72.7 normal / 28.7 far. Plain + `sp_exp_q50`: 79.3 normal / 61.3 far.
  Both + QRL: pending in the baseline-matrix jobs (bm16_both_qrl_ant / _antd5; read only).
- **Rule (filed)**: the stitched head HELPS our model if far goals rise above 28.7 beyond planner-seed spread (mean difference > 2 x the
  standard error of the 3-seed mean, and at least 8 points) WITHOUT lowering normal goals below 72.7 by more than 3 points (normal >= 69.7).
- Prediction (mine): far 45-65 (helps); normal 70-80. Earlier result: world-model fixes and learned distances do not stack, so I expect
  our model + stitched head no better than plain + stitched head (61.3) on far goals.
- Reported as its own table. Order: after the plain-model variants and the neighbour-source control, before T1-T3.

Also now due under the original pass rule (because `sp_exp_q50` passed): FourRoom normal + far (3 doors) and AntMaze 6 / 7 cells for
`sp_exp_q50` (plain model). FourRoom references (plain twin): plain 67.3 / 1.3, podreg and QRL rows of podist_table (QRL 100 / 45.3);
"matches QRL" thresholds as podist: FourRoom normal >= 95, far >= 35.3. Neighbour-source controls run for `sp_exp_q50` (the best variant).

## Addendum 7 (Dec 17): the same two heads on the LENGTH-LOSS-ONLY model, filed before any of its results

State when written: no result on `l2o_fact_uni_resid` or `l2o_rand_uni` exists (their jobs are queued). Plain rows as in Addendum 6,
plus `podexp` normal 77.3 (74/82/76).
- Model `l2o_rand_uni` (random lengths 1-3, no residual, training seed 42); planner twin `l2o_rand_uni_fd2`.
- Cache: its existing level-2 latent cache (`l3cache/llqrl_l2o_rand_uni_l2z_{train,val}.pt`, built for its QRL head; read only).
- Heads `sp_exp_q50` (neighbours mined in THAT model's latent, same rule) and `podexp`; k counted as in Addendum 6 (units of 2 level-1
  steps, not level-2 moves). Normal (`ant_l2_seg`) + 5 cells (`ant_l2_seg_d5`), planner seeds 42/43/44, 50 tasks.
- Reference: length loss, no head: 51.3 normal / 4.7 far.
- **Rule (filed)**: the stitched head HELPS this model if far goals rise above 4.7 beyond planner-seed spread (difference > 2 x the standard
  error of the 3-seed mean, and at least 8 points) and normal goals are not more than 3 points below 51.3 (normal >= 48.3).
- Prediction (mine): helps; far 40-60, normal 70-80 (the head, not the model, carries the far-goal gain).
- Reported side by side: plain, length loss, residual + length loss.

## Addendum 8 (Dec 17): headline question and decision rule, filed before any FULL result exists

Standing goal (user): does **FULL = residual + length loss (`<env>_l2o_fact_uni_resid`) + `sp_exp_q50` head trained on that model's own
latents** beat QRL and the other alternatives in all environments, at far goals, on real robot data, and OOD (Scene)?
State when written: no FULL cell has a result. Known: plain + `sp_exp_q50` AntMaze 79.3 / 61.3; plain + `podexp` 77.3 / 54.0.

Cells (training seed 42; planner seeds 42/43/44; 50 tasks): AntMaze normal, 5, 6, 7 cells; FourRoom normal and far (3 doors); Push-T;
Cube; Scene 20 / 80 / 160 / 240 steps; DROID (ranking; planner cost only if the DROID DISTCOST path works).
Per cell FULL is set beside: (a) the same model, no head; (b) the same model + QRL head; (c) plain + `sp_exp_q50`; (d) plain + QRL.
Baseline cells are the matrix agent's (bm16_*; read only). I run every FULL cell, (c), and (b) only where bm16 does not (Cube, AntMaze 6 cells).
Heads: same recipe everywhere (4 nearest cross-episode neighbours in the model's own level-2 latent, tau = q50 of the 1-macro-step
distance, 50% stitched pairs, target k1 + k2 + 1, expectile 0.2, 3e5 steps, batch 1024, seed 42; planner hook weight 1, POW 2, added).
k = level-1 steps / 2 in every environment (not level-2 moves). Hindsight-relabelling caveat applies to every head (ours and QRL).

**Test (per cell, FULL vs one alternative)**: paired over tasks. Per task, success = mean over the 3 planner seeds (same task file and
order for both methods). Statistic = mean over the 50 tasks of the per-task difference. Bootstrap over tasks (10,000 resamples, tasks
resampled with replacement, the 3 seeds kept together), 95% percentile interval. FULL **beats** the alternative if the interval lies
above 0; is **beaten** if it lies below 0; otherwise **within spread**. Cells with missing seeds are marked incomplete, not tested.
DROID ranking (one head seed, no tasks x seeds): difference >= 0.05 in long-window anchored Spearman, stated as a ranking result only.

**Headline rule**: the overall claim holds only if FULL is not beaten by any alternative in any cell AND FULL beats QRL (both (b) and (d))
in the far-goal cells (AntMaze 5 / 6 / 7 cells, FourRoom far, Scene 160 / 240) and the messy cells (DROID; T1 gauss 1536 where run).
Otherwise I report exactly the cells where it loses or is within spread. No environment is dropped after seeing results.
One training seed: a "within spread" cell that matters for the headline is flagged for seeds 43/44 (the author decides).

Prediction (mine): the claim as stated will NOT hold. On the plain model `sp_exp_q50` is below QRL at 5 cells (61.3 vs 68.7) and
earlier results say model fixes and learned distances do not stack. I expect FULL within spread of or below QRL at far goals in
AntMaze, near ceiling ties in FourRoom normal, small differences in Push-T / Cube / Scene 20-80. DROID: cross-episode neighbours may be
too sparse for the registered threshold (the 300-episode smoke found none); if the full split also has < 1% of anchors paired I report
"no stitching data" and the head is the within-episode control.

Compute: up to 6 GPU jobs at once (author), 3 processes per GPU where memory allows. Order: AntMaze -> Cube + Push-T -> FourRoom far
-> Scene -> DROID -> 6 / 7 cells; T1 after these; R1/R2 evaluations last (their pending evaluation array is cancelled, never started).
Live results: /scratch/js16012/tmp/bypass/stitchpos/FULL_matrix.md.
