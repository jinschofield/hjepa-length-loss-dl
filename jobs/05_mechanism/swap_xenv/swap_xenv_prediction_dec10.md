# Cross-environment stored-set swap: prediction (filed Dec 10, before any run)

## Question
Is the stored set (the level-2 planner's 4000 latent actions: mean = search start, 2-98% box = clip box, std = start noise) the shared cause of the length-loss gain?

## Correction to the brief
The FourRoom "swap" (91.3 -> 70.7; mean only 84.0; box only 85.3) did NOT use the plain model's stored set.
It used the length-loss model's own codes of length-2 segments (`ckpts/fourroom/fourroom_l2o_rand_uni/seed42/len2_queue.pt`, `save_len2_queue.py`).
The plain and length-loss action encoders have unrelated coordinates. A raw copy of one model's codes into the other is meaningless.

## Design
- Both models share the frozen level 1. The same training segments (lengths 1 and 2) are encoded by both action encoders.
- A linear map with bias is fitted on the paired codes in each direction (80/20 split). Script: `build_xswap_queue.py`.
- xin (necessity) = length-loss model + plain's real stored set, mapped into length-loss coordinates.
- xout (sufficiency) = plain model + the length-loss model's real stored set, mapped into plain coordinates.
- Training seed 42, planner seed 42, 50 tasks. Unchanged baselines are reused (Cube, Push-T, FourRoom: `wp/p42`, CPU; AntMaze: `ant_l2_seg/p42`, GPU).
- Only `QUEUE_OVERRIDE` differs from the baselines.

## Validity gate (checked before reading any success number)
1. Held-out R2 of the map is 0.7 or more in both directions at length 2.
2. Round trip: length-loss length-2 codes mapped into plain space match plain's real stored set. Std ratio and box ratio are 0.7 to 1.4. Mean shift is under 0.5 sd.
3. If an environment fails the gate, its swap rows are not interpretable. They are reported as "map not faithful", not as evidence.

## What the seed-42 baselines allow (known before the run)
- FourRoom: gain +34 (66 -> 100), CI [+22, +48]. This is the only clear gain at seed 42.
- Cube: +10 (40 -> 50), CI [-6, +26]. Weak.
- AntMaze: -2 (50 -> 48). No gain at seed 42. The AntMaze gain is at ts43 / ts44 (44 -> 68, 22 -> 68).
- Push-T: -6 (46 -> 40). No gain. Push-T is the control.
- So the necessity test (xin) is decisive only in FourRoom. Cube is weak. AntMaze and Push-T have no gain to remove at this seed.

## Predictions if "the stored set is the shared cause"
1. FourRoom xin: the gain mostly goes. xin is 80 or less (at least 60% of the +34 removed), with a paired CI that excludes 0 vs unchanged length loss.
2. FourRoom xout: plain gains. xout is 80 or more (at least 40% of the gain reproduced), with a CI that excludes 0 vs unchanged plain.
3. Cube: xin moves toward 40 and xout moves toward 50 (same signs as FourRoom; CIs may include 0).
4. Push-T: neither swap changes success by more than 10 points in either direction (the set differs, but the length loss does not help there).
5. AntMaze (seed 42): neither swap changes success by more than 10 points, because there is no gain at this seed.

## What refutes it
- FourRoom xin stays at 90 or more: the length-loss model plans well with plain's stored set. Then the stored set is not necessary.
- FourRoom xout stays at 72 or less: plain's planner does not improve with the length-loss stored set. Then the stored set is not sufficient. The gain lives in the model (predictor or score), not in the search's start and box.
- Necessary but not sufficient (xin drops, xout flat) means: the length-loss model needs its own set, but the set alone does not transfer the gain. Report it as that, not as confirmation.
- Push-T xout gains more than 10 points: the set helps where the length loss does not. Then the set is a general search setting, not the length-loss mechanism.

## Limits
- One training seed. A FourRoom result is one model pair. AntMaze needs ts43 or ts44 for a necessity test (not approved).
- A linear map shrinks variance when R2 < 1. The round-trip check measures how much.
- 50 tasks: a 10-point difference is inside the CI. Only FourRoom-sized effects are detectable.
