# Pre-registration: learned goal distances on DROID, by input dimension (2026-12-13)

Written before any GPU run. Code: /scratch/js16012/baselines/distance_droid/code (train_droid.py, droid_data.py, heads.py with T2G added).

## Question
On real robot data (DROID), do goal-distance heads that learn far distances from random pairs (QRL: push random pairs apart; CRL: in-batch negatives) rank time-to-goal worse than heads trained on within-trajectory positive pairs only (T2G margin ranking, podreg step-count regression, podsig = QRL's local constraint for all k + SIGReg instead of push-apart)? Does the gap grow with input dimension?

The author's hypothesis: QRL-style learning does not scale to high-dimensional robot data. Prior evidence against positive-only: Progress-JEPA (2607.25337) lost 85.3 to 77.3 on Push-T when it removed negatives. The design can show either outcome. A positive-only loss also has a known risk: nothing forces far or cross-episode pairs apart, so it can make unrelated states look close (checked by the cross-episode test).

## Data
- Inputs: frozen level-1 latents of the authors' 2-level DROID H-JEPA (droid_hjepa_l2 seed1). One state per level-1 step (5 fps, left view).
- Train: 35,032 episodes, 3.49M states, T 8-600 (median 73). Val: 64 episodes, 10,544 states, T 70-600 (median 105).
- Heads fit on train only. All metrics on val only. Every transform (PCA, standardisation) is fit on train.
- Time unit = one level-1 step (0.2 s).
- Extra representation: level-2 window-1 latents h_t = level-2 encoder(z_t) of the same model (384-d). It is not on the dimension axis.

## Dimension axis (choice and reason)
Real features, primary axis: pca16 -> pca64 -> full (384) -> hist4 (1536).
- pca16, pca64: top principal components of the train latent. They hold 58% and 89% of train variance.
- full: the 384-d latent. Its participation ratio is about 31.
- hist4: [z_t, z_t-1, z_t-2, z_t-3] at 1536-d. It is real high-dimensional input (frame history, as in real robot policies).
- Reason: every point is the same real data. Dimension grows by adding real directions, which are lower variance and more nuisance-laden. The heads standardise each input dimension, so the weak directions get equal weight. This is how high-dimensional robot inputs differ from low-dimensional state.
- Confound: PCA truncation also removes information. So the test is the RELATIVE change between head families along the axis, not the absolute level.

Secondary control: nuis1536 = [standardised z (384) ; 1152 stationary nuisance channels (sinusoids, periods 2-20 steps, per-episode phase)] rotated by a fixed random orthogonal matrix.
- This adds task-irrelevant, time-varying dimensions (a stand-in for lighting or background) at the same dimension as hist4.
- Compare it with full. It asks whether distractor dimensions break the random-pair objective more than the positive-only objectives.

## Heads and budget
- qrl (IQE, push-apart offset = 2 * T_max = 1200, code defaults)
- crl (NCE-binary, in-batch negatives, gamma 0.99)
- t2g (paper App. A: MLP 256-256-256 with LN+GELU, alpha softplus init 1, margin 1, K_max 23, AdamW 5e-5, wd 1e-3, clip 1)
- podreg (IQE, Huber regression to k, p(k=1) = 0.5, else k uniform to the episode end)
- podsig (IQE, relu(d - k)^2 <= 0.25^2 Lagrangian + SIGReg on the embedding)
- Reference: l2 = Euclidean distance in the same representation (no training). The raw-latent L2 is the `full` row.
- Equal budget: 50,000 updates at batch 1024 for every head (51M pairs or triples). Each head uses its paper learning rate. T2G's paper batch is 128; we use 1024 for equal samples. Seed 42 first. Seeds 43 and 44 follow only if seed 42 is informative and the budget allows.
- hilp is not run.

## Metrics (val only)
1. Goal-anchored Spearman (primary): for goals g (every 4th state) and earlier states t of the same episode, Spearman(d(s_t, g), g - t) over the states whose k = g - t lies in a window. Windows: short 1-8 (<= 1.6 s), medium 9-32, long 33-128, all. Averaged over goals.
2. Pairwise Spearman: the same over all (t, g) pairs of an episode, averaged over episodes.
3. Cross-episode AUC: P(d(state of another val episode, g) > d(s_t, g)), with s_t from g's episode at k 33-128 (long) or 9-32 (medium). 1 = unrelated states look farther than true far states. 0.5 = no separation.
4. Collapse: CV of d over random val pairs, participation ratio of the head embedding, d(k=1)/d(long).

## Predictions (registered)
- P1 (user hypothesis, QRL/CRL degrade with dimension): along pca16 -> full -> hist4, the long-window anchored Spearman of qrl and crl falls by more than that of podreg/podsig/t2g. Threshold: the drop (pca64 to hist4) for qrl or crl exceeds the mean positive-only drop by >= 0.05.
- P2 (positive-only keeps up): at full and hist4, the best positive-only head is within 0.03 of, or above, the best of qrl/crl on anch_long and anch_all.
- P3 (risk of positive-only): positive-only heads have lower cross-episode AUC than qrl/crl. Predicted: crl and qrl about 0.95 or more; podreg/t2g lower. podsig sits in between, because SIGReg spreads embeddings.
- P4 (nuisance): from full to nuis1536, qrl/crl lose more anch_long than the positive-only heads.
- P5 (reference): every learned head beats latent L2 on anch_long at full. Latent L2 flattens far from the goal, as in AntMaze.
- What would refute the hypothesis: qrl/crl at least as good as the positive-only heads at hist4 and nuis1536, with no larger drop along the axis. If so, report it plainly. Progress-JEPA's Push-T ablation points this way.
- Single seed: differences below 0.03 Spearman are treated as ties until 3 seeds exist.

## Not tested
- No closed-loop planning: DROID is open-loop data only. Ranking time-to-goal on held-out episodes is not planning success.
- Time-to-goal along a demonstration is not the shortest-path distance. Episodes may wander or pause, so a good quasimetric could legitimately rank some pairs below their time gap. This penalises QRL, which targets shortest paths, more than the step-count heads.
- One encoder (the authors' level 1). Dimension is varied by transforms, not by different encoders.
