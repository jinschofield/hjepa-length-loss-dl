# DROID comparison, strengthened: pre-registration (written 2026-12-16, before any new result)

State at the time of writing.
- No new evaluation or head has been run. The five pe_droid jobs have never started.
- Existing numbers that this file may use: the Dec 13 ranking table at head seed 42 (runs/main), and the Dec 14 end-distance table for plain / length loss / both at training seeds 42-44.
- "Ours" means: residual + length loss ("both", droid_l2o_fact_uni_resid_idm) for planning; podreg for the positive-only distance.
- The author hopes ours is better. Nothing below is tuned toward that. Every result is reported.

DROID is offline. There is no simulator and no success rate. The two measures are (a) time-to-goal ranking on held-out episodes and (b) open-loop action end distance on the 16 curated clips.

## Task 1. Four-variant planning table at training seeds 42-47

- Jobs: the five registered pe_droid jobs, moved to account torch_pr_1492_general. Same script (pack_droid_eval.sbatch), same models, same planner seeds 1-3. Nothing else changes.
- Metric and rule: exactly the Dec 14 file (droid_seeds_prediction_dec14.md). Unit = training seed (n = 6). d(A, s) = end distance(A, s) - end distance(plain, s). 95% paired t interval (t = 2.571).
- "Ours better" = for both: interval entirely below 0 AND mean improvement >= 0.10.
- "Ours worse" = interval entirely above 0 and mean >= 0.10.
- Otherwise: no difference established.
- Also reported with the same rule: both - length loss, both - residual, the two main effects, the interaction.
- Prediction (unchanged from Dec 14): no arm is established as better than plain. Point estimates: length loss -0.05, residual -0.05, both -0.10. Plain keeps the largest seed spread.

## Task 2. Ranking test at three head seeds (42, 43, 44)

- Code: baselines/distance_droid/code/train_droid.py, unchanged. Same budget (50,000 updates, batch 1024), same caches, same 64 validation episodes.
- New: head seeds 43 and 44 for qrl, crl, t2g, podreg, podsig in all six views. HILP (already in heads.py, GCRL defaults) at seeds 42-44 in all six views.
- The latent-L2 reference has no training and a fixed evaluation seed. It is one number per view. It is not re-run.
- Report: per-seed values, mean, sample SD (n = 3).
- Primary metric: anch_long (goal-anchored Spearman, k 33-128). Second: anch_all. Third: xAUC long.
- Rule per view and metric. Head A beats head B when mean(A) - mean(B) >= 0.03 AND the lowest seed of A is above the highest seed of B. Otherwise tie.
- "Ours better" on ranking = podreg beats every one of qrl, crl, t2g, hilp on anch_long in the two headline views (l2 and full).
- "Ours not better" = podreg ties or loses to at least one of them on anch_long in l2 or full.
- xAUC is reported as the known cost of a positive-only loss. "Ours better" on xAUC = podreg beats or ties the best baseline. "Ours worse" = some baseline beats podreg by the rule.
- Predictions.
  - P2a: podreg has the highest mean anch_long in at least 5 of 6 views. It beats qrl and crl by the rule in l2 and full.
  - P2b: podreg vs t2g on anch_long in l2 and full: podreg ahead in mean; the rule may give a tie in one of the two views.
  - P2c: podreg loses xAUC long to crl and qrl by the rule in every view (seed 42: 0.70 against 0.98-1.00).
  - P2d: seed SD of anch_long is below 0.03 for every head and view.
  - P2e (HILP, no prior DROID number): anch_long between qrl and t2g; xAUC long above 0.90. Low confidence.
- So the predicted verdict is split: ours better on time-to-goal ranking, ours worse on cross-episode separation.

## Task 3. Held-out-lab split

- Lab metadata exists. The cache stores an integer episode id. droid_cache.py defines it as a position in the seed-0 permutation of droid_paths_minus16_256p.csv. The CSV path holds the lab: droid_256p/1.0.1/<LAB>/<success|failure>/<date>/<episode>. So lab(e) = path[perm[e]] field 3.
- 13 labs in the training list: AUTOLab, CLVR, GuptaLab, ILIAD, IPRL, IRIS, PennPAL, RAD, RAIL, REAL, RPL, TRI, WEIRD.
- Held-out labs, chosen by a fixed rule before any result: alphabetical order, every third lab starting at the second = CLVR, IPRL, RAD, RPL. That is 15,051 of 74,896 listed episodes (20%).
- Sets, all from the cached training list (35,032 episodes). Selection seed 0. Evaluation episodes need T >= 70 level-1 steps (the minimum of the existing validation set).
  - head training: all cached episodes of the 9 other labs, minus the ID validation episodes.
  - ID validation: 200 random episodes of the 9 training labs, never fitted.
  - OOD test: 200 random episodes of the 4 held-out labs, never fitted.
  - Secondary: the existing 64 validation episodes, split by lab (44 from training labs, 20 from held-out labs).
- Views: full (384-d level-1 latent) and l2 (authors' level-2 window-1 latent). Heads: latent L2, qrl, crl, t2g, podreg, podsig, hilp. Head seeds 42-44. Same budget as Task 2.
- Limit of the test: the frozen encoder (authors' levels 1 and 2) was trained on all labs. Only the distance heads are held out from the four labs. This tests head generalisation, not encoder generalisation.
- Metrics: anch_long, anch_all, xAUC long on ID and on OOD. Gap = OOD - ID. The latent-L2 reference gap shows how much of a gap is the data (labs differ in episode length and motion), not the head.
- Rule. Excess gap of a head = its gap - the latent-L2 gap of the same view.
- "Ours better" OOD = podreg beats every one of qrl, crl, t2g, hilp on OOD anch_long in both views (Task 2 rule), AND podreg's excess gap on anch_long is not more negative than the best baseline's by 0.03 or more.
- "Ours not better" = either part fails.
- Predictions.
  - P3a: gaps are small. For every head, |excess gap| on anch_long is below 0.05.
  - P3b: the head order on OOD anch_long equals the order on ID. podreg stays first.
  - P3c: xAUC long of qrl and crl falls by less than 0.02 from ID to OOD. podreg stays the lowest.
  - P3d: no head family is shown to generalise across labs better than another (all excess gaps within 0.03 of each other).

## Task 4. Learned distance as the planner cost on DROID

- Model: plain (droid_l2o_fixed3_idm) and its fd3 twin. Training seed 42 first. Seeds 43 and 44 (ts43, ts44) follow if seed 42 runs cleanly.
- Head input: the level-2 window-1 latent of THIS plain model at every level-1 step of the head-training episodes (baselines/distance/build_cache.py; it asserts the twin has the same level-2 encoder hash). The runs/main l2 heads use the authors' level-2 encoder. They do not match the planner. So new heads are trained per plain model.
- Head training data: l3cache/droid_l1_train.pt only. The 16 evaluation-clip episodes are not in the training list (checked: 0 of 16). Two of them are in the 64-episode validation list; validation is used for a ranking check only, never for fitting.
- Heads: qrl, crl, t2g, podreg. Also hilp if its smoke test passes. Head seed 42. 50,000 updates, batch 1024.
- Planner: DISTCOST hook at level 2, head term ADDED to the goal cost, weight 1, POW 2, scaled so the head term equals the state-space term at the start (the simulator convention). Same config droid_l2, same 16 clips, planner seeds 1-3. The eval job checks the head's encoder hash against the twin.
- One extra cell, labelled secondary: t2g in its native mode (DISTCOST_ONLY=1, POW 1), as in the simulator T2G study.
- Metric: ate/end_distance, mean over 3 planner seeds x 16 clips, per training seed.
- Rule (Dec 14 rule, unit = training seed). With three training seeds, t = 4.303.
  - "Ours better than plain + head X" = paired interval of both - (plain + X) entirely below 0 AND mean <= -0.10.
  - "Ours worse" = interval entirely above 0 and mean >= 0.10.
  - Otherwise: no difference established. With one training seed there is no interval; the result is then descriptive only.
  - Same rule for (plain + X) - plain ("the head helps the plain planner").
  - Secondary, descriptive: clip-level paired difference over the 48 (clip, planner seed) cells and the share of cells won.
- Also reported: podreg against qrl / crl / t2g as the cost (same rule).
- Predictions.
  - P4a: no head changes plain's end distance by 0.10 or more in the mean over seeds. |(plain + X) - plain| < 0.10 for qrl, t2g, podreg.
  - P4b: crl is the most likely to hurt (its distance is not a metric and is flat near the goal); predicted +0.00 to +0.15.
  - P4c: both (ours) has a lower mean than every plain + head cell, by 0.05 to 0.15. The rule will NOT establish it at three training seeds (interval includes 0).
  - P4d: podreg as the cost is within 0.10 of qrl and t2g as the cost. No head is established as better than another.
- Reason for the weak predictions: the end distance is measured over a 36-step open-loop window. Plain latent distance already ranks short windows well (anch 1-8 = 0.82 at seed 42). Learned heads gain only at long range, which this window barely reaches.

## Compute
- Account torch_pr_1492_general, partition l40s_public, --requeue. At most 4 of these jobs run at once. A CPU smoke test runs before each new job kind.
- Estimate: Task 1 about 4 GPU-h, Task 2 about 4, Task 3 about 3, Task 4 about 5.
