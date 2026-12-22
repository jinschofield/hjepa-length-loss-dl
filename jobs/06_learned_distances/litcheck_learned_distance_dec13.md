# Literature check: learned goal distance for latent world-model planning (2026-12-13)

Our setting: H-JEPA (LeWM-style: latent prediction + SIGReg), gradient-descent planner on latent L2 to goal, L2 goes flat far from the goal.
- (a) learned goal-distance head (CRL / QRL-IQE / HILP) on frozen latents, hindsight pairs, added to planner cost; QRL composes beyond training horizon.
- (b) positive-only distance head: within-trajectory pairs, IQE, regression to step count OR upper-bound constraint + SIGReg instead of random-pair push-apart.
- (c) in-model loss: world-model latent L2 tracks temporal distance (positive pairs + SIGReg); no extra model.

Method: web search plus abstract/HTML method-section reads (arXiv to Dec 2026). Details marked "abstract only" were not checked in the full text. Many 2026 papers below were posted after my training cutoff. I checked each arXiv abs page exists. All method details come from those reads, not memory.

NOTE ON NAMES: two different papers use the name "TD-JEPA". Bagatella et al. 2510.00739 is zero-shot RL. 2607.25337 (Bai & Xiong) is now titled "Progress-JEPA". Its v1 was titled "Temporal-Distance JEPA". arXiv 2610.06805 "H-JEPA" (Zhang, Terver, Rabbat, LeCun, Balestriero) is a different group's hierarchical JEPA with the same name as our project.

## Q1. Learned goal distance / value as the planning cost of a latent world model

| Paper | What they do | Closeness |
|---|---|---|
| Destrade, Bounou, Le Lidec, Ponce, LeCun. "Value-guided action planning with JEPA world models". arXiv 2601.00844 (Dec 2025). https://arxiv.org/abs/2601.00844 | Encoder trained so V(s,g) = -‖E(s)-E(g)‖₂ (or a Wang & Isola quasimetric) fits a goal-conditioned value. The fit is IQL-style expectile TD with reward -1[s≠g] and a stop-grad target. Goals are the trajectory end plus random in-batch goals. "Sep" variants train the encoder on the value loss alone, then predictor. "VF_pred" sums the value loss with the JEPA prediction loss (VCReg or EMA anti-collapse, not SIGReg). Planner is MPPI with the value as cost. Wall/Maze (PLDM codebase). Results: VF_quasi(Sep) is best (0.71/0.96/0.63). Joint VF_pred is WORSE than pred-only (0.55/0.75/0.49). They also test a "regressive" baseline (successive-state distance = 1) and a contrastive baseline (random-pair negatives). | **Very close to (c)**: shapes the JEPA latent so L2 = cost-to-go and plans on it. Differences: TD/IQL with random goals (implicit negatives via the -1 reward), not positive-only regression. VCReg not SIGReg. MPPI not gradient. Flat, not hierarchical. Their joint version hurt. Also overlaps (a) through the quasimetric variant. Not positive-only. |
| Yu, Ye. "Time-to-Goal: Learned Temporal Metrics for Long-Horizon Planning with JEPA World Models". arXiv 2611.05847 (Nov 2026). https://arxiv.org/abs/2611.05847 | Small MLP f on FROZEN LeWM latents. d = α‖f(a)-f(b)‖₂. Margin-ranking loss on within-clip triples (anchor, near t+k, far t+k+Δ), up to K_max=23. No cross-trajectory negatives. Symmetric. **Gradient-based planner (AdamW)**. Replaces the Euclidean cost. FourRoom, Visual AntMaze, Push-T, Cube (H-JEPA 2610.06805 task setup). Average success 32.7% to 63.0%. Reports that the Euclidean cost loses temporal contrast at long offsets in AntMaze/FourRoom. No horizon-generalisation or stitching claim. | **Very close to (a)/(b)**: same base model family, same planner type, same four envs. Positive-only within-trajectory supervision (ranking). Gap: symmetric metric not quasimetric, no IQE, no regression to step count, no SIGReg, no composition beyond K_max, flat not hierarchical. |
| Moukheiber, Xue, Chen. "How Long, Not How Close: A Learned Temporal Metric for Planning in Latent World Models" (TEMPO). arXiv 2610.04988 (Oct 2026). https://arxiv.org/abs/2610.04988 | MLP F (192 to 64 d) on frozen latents, symmetric L2. Same-episode pairs only. Smooth-L1 regression of ‖F(z_t)-F(z_{t+k})‖ to k/25 for k≤75. A hinge pushes pairs >75 steps to ≥3, still within episode. No cross-episode negatives. No anti-collapse. Blended 0.5/0.5 with latent L2 on the terminal state. CEM (LeWM, PLDM planners). 11 envs. TwoRoom at 3 plans: 36% to 99%. Lists quasimetric as future work. Explicitly contrasts with in-model methods (RC-aux, TD-JEPA, HILP). | **Essentially (b)-regression, but symmetric**: positive-only, regression to step count, frozen head, blended cost. Gap: no IQE/asymmetry, no SIGReg, CEM not gradient, calibrated only to 75 steps, no composition test. |
| Bai, Xiong. "Progress-JEPA (v1: Temporal-Distance JEPA): Plan-Aware Representation Learning for Latent World Model Predictive Control". arXiv 2607.25337 (Jul 2026; v4 Dec 2026; KDD-2027). https://arxiv.org/abs/2607.25337 | Joint objective L_pred + L_roll + λ_td L_td + SIGReg on LeWM. MRN head d_ψ on the latents. Smooth-L1 regression of d_ψ(z_i,z_j) to j-i for same-trajectory pairs. Hinge ReLU(m - d_ψ) on cross-trajectory goals (negatives). No loss on ℓ2 itself. ℓ2 is shaped only indirectly through the shared encoder. CEM/iCEM. Plans with d_ψ (Two-Room, Reacher) or ℓ2 (Push-T, Cube). Push-T ablation WITHOUT negatives: 82.7 to 72.0 (blend), 85.3 to 77.3 (ℓ2). No horizon generalisation test. | **Close to (c), and has a positive-only ablation relevant to (b)**: in-model, SIGReg, step-count regression. Differences: separate MRN head plus negatives. ℓ2 not directly regressed. Their positive-only variant was worse on Push-T (3 seeds). |
| Li, Li, Maeda, Ogawa, Haseyama. "Predictive but Not Plannable: RC-aux for Latent World Models". arXiv 2605.07278 (NeurIPS 2026). https://arxiv.org/abs/2605.07278 | Auxiliary losses on LeWM: multi-horizon open-loop rollouts plus budget-conditioned reachability supervision with temporal hard negatives. Uses a reachability-aware planner (abstract only). | In-model shaping (c-like) with negatives. Reachability within budget, not metric distance. |
| Li et al. "World Model Control by Trajectory Reachability Models: From Latent Distance to Task Progress" (TRM). arXiv 2605.22164 (May 2026). https://arxiv.org/abs/2605.22164 | Learned pairwise state cost from temporal relations in logged trajectories. Replaces Euclidean terminal cost. World model and planner fixed. LeWM TwoRoom 7.0% to 96.7%. PLDM 32.7% to 84.0%. Also finds the position subspace is 0.5-0.7% of squared distance. Negative sampling not checked (abstract only). | (a)-type external learned cost on frozen model. |
| Singh. "The Objective Is the Bottleneck: Latent World Models Encode What Their Planners Cannot Use". arXiv 2608.12959 (Aug 2026). https://arxiv.org/abs/2608.12959 | Squared latent distance saturates and even falls with distance (TwoRoom, LeWM repro). Swapping only the objective gives 26% to 98% at offset 100. A head learned from frame separation plans better than a position probe ("reachability, not proximity"). | Diagnosis that matches our "flat far from goal" finding, plus an (a)/(b)-type head. Head details not checked. |
| Sommer, Schilling. "Reinforced Planning with Latent World Models" (RP1). arXiv 2608.18669 (Aug 2026). https://arxiv.org/abs/2608.18669 | TD-trained (quasimetric-style, per search snippet) goal-conditioned critic over imagined outcomes, plus a learned plan-improvement operator through a differentiable world model. | (a)-adjacent: learned critic, but used to train an update operator, not added to a fixed planner's cost. |
| Hu et al. "Reperesentation [sic] Geometry Matters for Planning with JEPA World Models" (SCALE). arXiv 2608.16287 (Aug 2026). https://arxiv.org/abs/2608.16287 | Adds a term to LeWM that correlates latent pairwise distances with privileged task-state distances during training. Keeps Euclidean planning. | (c)-type in-model geometry shaping, but toward privileged state distance, not temporal distance. |
| Wang et al. "Decision-Metric Alignment in Latent World Models" (DA-LeWM). arXiv 2608.18746 (Aug 2026). https://arxiv.org/abs/2608.18746 | Diagnostics (Plan-Real Spearman) for Euclidean cost ranking. Adds inverse-dynamics and goal-action heads. Keeps the Euclidean cost. | In-model shaping, but not by temporal distance. |
| Fu, Ning. "Control-Geometry Straightening for Sampling-Based Latent Planning". arXiv 2609.35603 (Sep 2026). https://arxiv.org/abs/2609.35603 | Auxiliary loss that matches action cosine similarities to latent-difference cosines. | Angles, not distances. Weakly related to (c). |
| Ren, Wang, Hoang, Kuang, LeCun. "The Content-Geometry Tradeoff in World Models: When JEPA Learns Latent Maps". arXiv 2611.35007 (Nov 2026). https://arxiv.org/abs/2611.35007 | SVReg (sliced variance floor) makes latent distances track progress in navigation/reaching. Slow SVReg keeps slow factors. | The anti-collapse regulariser itself yields map-like distance. Relevant background for (c). No temporal-distance loss. |
| Hu. "The Sense Paradigm for World Models". arXiv 2611.19796 (Nov 2026). https://arxiv.org/abs/2611.19796 | Encoder trained only by InfoNCE over directed d(x→y) = Σ ReLU(y_i - x_i). Positive = later state of the same trajectory. In-batch negatives. No separate anti-collapse. Planning uses round-trip (L1) cost. | In-model directed geometry, but contrastive (negatives) and not regressed to step counts. |
| Zhang, Terver, Rabbat, LeCun, Balestriero. "H-JEPA: End-to-End Learning of Hierarchical World Models for Visual Planning". arXiv 2610.06805 (Oct 2026). https://arxiv.org/abs/2610.06805 | Hierarchy of action-conditioned JEPAs. Top-down planning. AntMaze 18% to 73%. Cost form not given in the abstract. | Hierarchical base, no learned distance (abstract only). |
| Zhang et al. "Hierarchical Planning with Latent World Models" (HWM). arXiv 2604.03208 (Apr 2026). https://arxiv.org/abs/2604.03208 | Zero-shot hierarchical MPC. The high-level latent is the low-level subgoal. Latent-distance cost. | No learned distance. |
| Sobal et al. "Learning from Reward-Free Offline Data: A Case for Planning with Latent Dynamics Models" (PLDM). arXiv 2502.14819 (2025). Zhou et al. "DINO-WM". arXiv 2411.04983 (2024). Maes et al. "LeWorldModel". arXiv 2603.19312 (2026). | Base latent planners with Euclidean goal cost. | Baselines only. |
| Others seen, not central: Zhao et al. Dual-WM 2609.37644 (two latent spaces, no distance learning). Xiang & Liu 2610.26179 (goal-conditioned subgoal net on frozen HWM, no distance). Boylan & Hokamp AC-MTM 2608.17542 (contrastive inverse dynamics replaces SIGReg). | | Not overlapping. |
| TD-MPC goal-conditioned variants | Not searched in depth. I found no 2025-26 TD-MPC goal-conditioned paper using a learned temporal distance as cost in this pass. | Unknown. |

## Q2. Latent geometry where Euclidean distance = temporal distance, without negatives

| Paper | What they do | Closeness |
|---|---|---|
| Park, Kreiman, Levine. "Foundation Policies with Hilbert Representations" (HILP). ICML 2024, arXiv 2402.15567. https://arxiv.org/abs/2402.15567 | ‖φ(s)-φ(g)‖ trained as an IQL goal-conditioned value (expectile TD). Goals are future plus random states. The -1 reward acts as implicit push-apart. | The template behind Destrade. Euclidean = temporal distance, but via TD with random goals, not positive-only. |
| Bae, Park, Lee. "TLDR: Unsupervised Goal-Conditioned RL via Temporal Distance-Aware Representations". CoRL 2024 (PMLR 270), arXiv 2407.08464. https://arxiv.org/abs/2407.08464 | Uses temporal-distance-aware representations (METRA/QRL/HILP-style) for goal selection, exploration and GCRL rewards. | Consumer of temporal-distance representations. Not a negative-free shaping loss. Not a world model. |
| Park, Mann, Levine. "Dual Goal Representations". ICLR 2026, arXiv 2510.06714. https://arxiv.org/abs/2510.06714 | Represents a goal by its temporal distances from all states (learned from a temporal distance function). | Uses a learned temporal distance as representation. Not in a world model. Not positive-only. |
| Myers, Zheng, Dragan, Fang, Levine. "Temporal Representation Alignment" (TRA). NeurIPS 2025, arXiv 2502.05454. https://arxiv.org/abs/2502.05454 | Time-contrastive (InfoNCE) alignment loss on policy representations gives compositional generalisation. | Contrastive (uses negatives). |
| Bagatella, Pirotta, Touati, Lazaric, Tirinzoni. "TD-JEPA: Latent-predictive Representations for Zero-Shot RL". ICLR 2026, arXiv 2510.00739. https://arxiv.org/abs/2510.00739 | TD-trained multi-step latent predictor recovers successor features. Non-contrastive. | Non-contrastive JEPA with long-horizon structure, but successor features, not a distance metric. |
| Bohlinger, Peters. "ChronoSRL: Temporal Geometry for Self-Supervised RL". arXiv 2609.36238 (Sep 2026). https://arxiv.org/abs/2609.36238 | Embedding distance regressed to observed goal-reaching time. Unreached and cross-trajectory goals pushed ≥ one horizon away. | Regression to time, like (b), but with negatives, in a critic, not a world model. |
| Progress-JEPA 2607.25337, TEMPO 2610.04988, T2G 2611.05847, Destrade 2601.00844 | See Q1. | Q1 has the details. TEMPO and T2G are positive-only (external heads). Progress-JEPA's positive-only ablation is worse. |
| Content-Geometry Tradeoff 2611.35007 | Variance-floor anti-collapse alone gives progress-tracking distances. | Evidence that the regulariser shapes distance. Relevant to (c). |
| Search for "Euclidean latent L2 directly regressed to step count + SIGReg, positive pairs only, inside the world model" | **Not found.** | See verdict. |

## Q3. Quasimetrics from positive pairs only; composition / stitching

| Paper | Negatives? | Composition shown? |
|---|---|---|
| Wang, Torralba, Isola, Zhang. "Optimal Goal-Reaching RL via Quasimetric Learning" (QRL). ICML 2023, arXiv 2304.01203. https://arxiv.org/abs/2304.01203 | Max E_random[d(s,g)] subject to a local constraint d(s,s')≤1. Random pairs are pushed apart. Not contrastive, but not positive-only. | Recovers optimal (shortest-path) distance by construction. The maximisation is what makes it optimal. |
| Wang, Isola. "Improved Representation of Asymmetrical Distances with Interval Quasimetric Embeddings" (IQE). arXiv 2211.15120. https://arxiv.org/abs/2211.15120 | Architecture only. | n/a |
| Myers, Ji, Eysenbach. "Horizon Generalization in Reinforcement Learning". ICLR 2025, arXiv 2501.02709. https://arxiv.org/abs/2501.02709 | Theory: horizon generalisation follows from planning invariance. Quasimetric methods (QRL, CMD) show it empirically. | Yes, the main reference for (a)'s composition claim. |
| Myers, Zheng, Eysenbach, Levine. "Offline GCRL with Quasimetric Representations" (TMD). NeurIPS 2025, arXiv 2509.20478. https://arxiv.org/abs/2509.20478 | L_NCE (InfoNCE, in-batch negatives) + TD invariance + action invariance. MRN. Without L_NCE: pointmaze-teleport-stitch 29.3 to 9.8. | Stitching gains on OGBench stitch sets. Shows negatives matter in their setup. |
| Zheng, Myers, Eysenbach, Levine. "Multistep Quasimetric Learning for Scalable GCRL" (MQE). ICLR 2026, arXiv 2511.07730. https://arxiv.org/abs/2511.07730 | No explicit contrastive or push-apart term in the method text read. Multistep MC + TD backup (LINEX/Bregman) over all batch goals g_j, plus action invariance. MRN. Whether g_j includes cross-trajectory goals is not explicit. The all-pairs batch backup likely acts on non-reachable pairs. | Yes. The only nonzero method on antmaze-colossal-stitch (27.6%) at about 10x the training length. Stitching on BridgeData. **Closest to a "negative-free" quasimetric with composition**, but not strictly positive-pairs-only. |
| Myers, Zheng, Mees, Levine, Fang. "Learning Temporal Distances: Contrastive Successor Features Can Provide a Metric Structure" (CMD). ICML 2024, arXiv 2406.17098. https://arxiv.org/abs/2406.17098 | Contrastive. | Quasimetric from contrastive successor features. Some stitching. |
| Kobanda et al. "Offline GCRL with Projective Quasimetric Planning" (ProQ). arXiv 2506.18847 (2025). https://arxiv.org/abs/2506.18847 | Quasimetric used as repulsive energy over keypoints, plus an OOD classifier. | Graph planning over keypoints. 2D navigation only. |
| Jiang et al.(?) "Episodic Novelty Through Temporal Distance" (ETD). arXiv 2501.15418. https://arxiv.org/abs/2501.15418 | Contrastive (potential-minus-quasimetric energy). | Exploration bonus, not planning. (Author list not verified.) |
| TEMPO, T2G (Q1) | Positive-only, but symmetric metrics, not quasimetrics. | No composition beyond the training offsets tested (T2G K_max=23. TEMPO is calibrated to 75 steps and only orders pairs beyond). |
| Search for "IQE/MRN quasimetric trained from within-trajectory pairs only (regression or upper-bound constraint) with a distributional regulariser (SIGReg/VICReg) replacing QRL's push-apart, with a composition test" | **Not found.** | See verdict. |

## Verdict

**(a) Learned goal-distance head on frozen latents, added to the planner cost: largely done.**
- TEMPO (2610.04988) does it with a blend into the CEM cost.
- TRM (2605.22164) and Singh (2608.12959) replace the Euclidean cost.
- T2G (2611.05847) replaces the cost on frozen LeWM with a GRADIENT planner on FourRoom/AntMaze/Push-T/Cube, our exact env set, and diagnoses the long-offset flatness in AntMaze/FourRoom.
- Destrade (2601.00844, Sep variant) trains a separate value/quasimetric encoder and plans on it with MPPI.
- What remains:
  - A head on a HIERARCHICAL JEPA (none of these is hierarchical; T2G only uses H-JEPA as a baseline).
  - An explicit QRL/CRL/HILP comparison on frozen JEPA latents.
  - A demonstrated composition / horizon-generalisation result beyond the training horizon inside a latent planner. None of the JEPA papers tests it. MQE/TMD/Myers show it only in model-free GCRL.

**(b) Positive-only distance head: partly done, without the quasimetric and SIGReg parts.**
- TEMPO is a positive-only, within-episode, step-count-regression head. Its metric is symmetric, with no anti-collapse.
- T2G is positive-only within-clip ranking. Its metric is symmetric.
- Progress-JEPA's no-negatives ablation was worse on Push-T (in-model, MRN, 3 seeds). This is prior evidence against (b) that we should address.
- MQE has no explicit push-apart term but does all-pairs batch backups.
- Not found:
  - An IQE quasimetric trained from positive pairs only.
  - "Upper-bound constraint + SIGReg in place of QRL's random-pair maximisation".
  - Any test of whether such a head composes beyond the training horizon.
- These parts look novel.
- Caveat to state in any write-up: SIGReg is itself a batch-level spreading term (implicit repulsion). So "no negatives" means no explicit pairwise negatives, not no repulsion.

**(c) In-model loss so the world model's own L2 tracks temporal distance: closely approached by two papers.**
- Destrade's VF_pred (2601.00844) shapes the JEPA encoder so -L2 = goal-conditioned value, jointly with prediction. But:
  - it uses HILP-style expectile TD with random goals (not positive regression);
  - it uses VCReg/EMA (not SIGReg) and MPPI;
  - the joint version underperformed.
- Progress-JEPA (2607.25337) adds step-count regression + cross-trajectory negatives through an MRN head, jointly with SIGReg on LeWM. ℓ2 is shaped only indirectly.
- Not found:
  - Regressing the world model's own Euclidean L2 directly to step count from positive pairs, with SIGReg as the only anti-collapse.
  - Doing that in a hierarchical model with a gradient planner.
- The novelty margin is narrow: it is a specific combination of Destrade and Progress-JEPA.
- Both papers report results we must engage with: Destrade's joint training hurt, and Progress-JEPA's negative-free variant hurt.

**Must-cite set:** Destrade 2601.00844, Progress-JEPA 2607.25337, TEMPO 2610.04988, T2G 2611.05847, TRM 2605.22164, RC-aux 2605.07278, Singh 2608.12959, HILP, QRL/IQE, Myers horizon generalisation 2501.02709, TMD 2509.20478, MQE 2511.07730.

**Unverified / limits:**
- TRM and RC-aux negative-sampling details and the Singh head details come from abstracts only.
- The TEMPO appendix was partly unread.
- ETD's author list was not checked.
- Goal-conditioned TD-MPC variants were not searched in depth.
