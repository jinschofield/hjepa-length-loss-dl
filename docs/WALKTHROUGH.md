# Code walkthrough: the length loss

This guide is a reading order through the code.
It follows one training step and one planning call, and then each test.
Line numbers are for the commit that last changes this file.
Paths are relative to the repository root, unless I say otherwise.

## What is the shortest path to the change?

The change has three parts, and all three are in the top level.
1. **Random lengths.** Each training segment is 1, 2 or 3 lower-level steps long, drawn at random (`h_jepa/segmentation.py:36`, `BoundaryTable.random_lengths`).
2. **Length input.** The predictor sees the segment length (`h_jepa/models/jepa.py:135`, `dur_embed`).
3. **Length loss.** A head predicts the length of each segment from the state and the latent action. Its cross-entropy is added to the loss (`h_jepa/train_l3.py:392–395`).

## What are the parts of the model?

I read `h_jepa/models/jepa.py` in the following order.
1. `class JEPA` (line 159) is one level of the hierarchy: an encoder, an action encoder, a predictor and a store of latent actions.
2. `segment_states_and_actions` (line 120) cuts the level-1 stream into segments of the given lengths.
   - The level-2 states are the level-1 states at the segment boundaries, encoded again (line 128).
   - The action encoder pools the real actions of each segment into one latent action. Steps past the end of the segment are masked (lines 131–134).
   - The conditioning is the embedded latent action plus the embedded length, scaled by the longest length (line 135).
3. `configure_segmentation` (line 184) adds the length modules.
   - `seg_d_min` and `seg_d_max` are set on line 190.
   - The length input `dur_embed` is on line 193.
   - The length head `dur_head` is on line 194. It outputs one score per allowed length.
4. `predict_duration` (line 209) is used at planning time, where the head picks the most likely length (line 212).
5. `rollout` (line 614) holds `embed_actions` (lines 642–658).
   - The head predicts a length for each planned latent action (line 652).
   - A forced length replaces it when the model is an evaluation twin (lines 653–654).
   - The length embedding is added to the latent action (line 658).

## How is the top level trained?

`h_jepa/train_l3.py` trains one upper level on a cached stream of a frozen lower level.
1. `main` (line 526) reads the flags.
   - `--mode random --d_min 1 --d_max 3 --hist "1:0.34;2:0.33;3:0.33"` gives random lengths (lines 528–529).
   - `--dur_loss_weight` is the weight of the length loss (default 0.1), and `--no_dur_input` replaces the length input with a constant (line 533).
2. The random generators are seeded from `TRAIN_SEED` (lines 600–601).
3. The lower level is loaded and frozen (lines 620–624).
4. `build_table` (line 109) makes the segment boundaries. In random mode it draws new lengths each epoch with a new seed (lines 152–155).
5. With `--no_dur_input`, `dur_embed` is wrapped in `ConstDur` (lines 667–669; `h_jepa/models/module.py:380`). The predictor then sees length 2 for every segment.
6. The optimizer is AdamW with a cosine schedule (lines 683–685). The loop (from line 729) calls `level3_losses` for each batch (line 749).
7. `level3_losses` (line 275) computes the loss.
   - It segments the stream (line 276) and predicts the next state (line 281).
   - It takes the mean squared error to the next real state (line 294) and adds SIGReg (lines 295–296).
   - The length head reads the state and the latent action, with no length embedding, because the embedding would give away the answer (line 392).
   - The target is the true length (line 393).
   - The loss is prediction + SIGReg + weight × length cross-entropy (line 395).
8. Each step stores the latent actions of the batch (line 769). The planner later reads this store.
9. The checkpoint is saved whole (line 790).

## What are the controls?

- **Fixed length 2** is `--mode fixed --stride 2`. Every segment has length 2. This is the plain baseline.
- **Random lengths, no loss** is `--mode random ... --dur_loss_weight 0`. Lengths vary, but nothing makes the model separate them.
- **Loss, no length input** is `--mode random ... --no_dur_input`.
- **Length held at planning time:** the script `h_jepa/make_forced_dur.py <name> <name>_fd2 2` copies a checkpoint and forces the planned length to 2. All results compare models at the same held length.

## How does the planner use the model?

1. `h_jepa/eval.py:17` calls `run_planning_eval` (`h_jepa/planning_eval.py:442`), which builds the planner with `build_solver` (line 216).
2. `h_jepa/hierarchical_solver.py` holds the hierarchical planner.
   - `HierarchicalSolver.solve` (line 106) and `_solve_pass` (line 144) plan the top level first. The first planned level-2 state is the waypoint for level 1.
   - `LevelCostModel.get_cost` (line 757) gives the cost: the distance between the imagined last state and the goal state, in level-2 space.
   - `get_latent_action_queue` (line 718) returns the planner's stored set of real latent actions.
3. `stable_worldmodel/solver/gd.py` holds `GradientSolver` (line 14).
   - `_get_action_prior_stats` (line 163) takes the start mean and the start noise from the stored set.
   - `_get_action_clip_bounds` (line 177) sets the clip box to the 2% and 98% quantiles of the stored set (lines 195–196).
   - `solve` (line 275) runs AdamW over the latent actions and clips them to the box after each step (line 376). The early stop is on lines 381–395.

The stored set sets where the search starts and how far it may go, and the length loss changes the stored set.

## How do I test the cause?

The planner hooks are environment variables in `h_jepa/hierarchical_solver.py`. All are off by default.
1. **A position read-out in the score of the plain planner** (`POSCOST`, lines 805–819). `h_jepa/fit_posprobe.py` fits the read-out on training episodes. The hook scales its term to equal the latent term at the start of the search. The jobs are `jobs/05_mechanism/pack_eval_pc.sbatch` and `jobs/05_mechanism/pack_eval_pc_dec11.sbatch`.
2. **A stored set of length-2 latent actions only.** `h_jepa/save_len2_queue.py` encodes training segments at length 2. `QUEUE_OVERRIDE` swaps the whole stored set at planning time (lines 720–729).
3. **A swap of only some parts.** `QUEUE_OVERRIDE_PARTS` is any of `mean`, `std`, `box` (`_queue_override_parts`, lines 731–755).
   - The planner reads the stored set twice: once for the start mean and noise, and once for the clip box.
   - The function finds which of the two is calling (lines 747–752) and returns the swapped version only for the named parts.
   - It prints which parts it swapped, so a swap that silently fails shows up in the log (lines 745 and 754).
   - The jobs are in `jobs/05_mechanism/q2parts_feeder.sh`, and the table is `jobs/05_mechanism/q2parts_table.py`.
4. **A learned distance in the score** (`DISTCOST`, lines 820–837). The heads are in `baselines/distance/heads.py` and `baselines/distance_t2g/heads.py`. `DISTCOST_ONLY=1` makes the head the only cost (line 837).
5. **A log of each top-level plan** (`HJEPA_DIAG`, from line 200). The share of the way that the first plan leaves is computed from this log.

## How do I measure the distance curve?

- `h_jepa/diag_farplan.py` and `h_jepa/diag_goaldist.py` measure the planner's distance against the real distance on expert trips.
- `h_jepa/diag_levelflat.py` measures the same curve for each level of the hierarchy (`jobs/01_problem/levelflat/levelflat.sbatch`).
- `h_jepa/diag_l1_reach_wp.py` measures how far the plan of the lower level reaches toward its waypoint.
- `jobs/01_problem/levelflat/diag_planparts.py` and `diag_goalparts.py` read the block, the angle and the pusher of Push-T from the imagined states with linear probes.

## How do I test composition?

- **Far goals in AntMaze.** The configs are `h_jepa/config/eval/ant_l2_seg_d5.yaml` (5 cells), `ant_l2_seg_c6.yaml` (6 cells) and `ant_l2_seg_d7.yaml` (7 cells).
- **Far goals in FourRoom.** The 3-door task file `fourroom_tp35_cross3_goal115_n50_d1.pt` is made by `jobs/06_learned_distances/far_tasks_gen.sbatch`, with the goal offset and step budget given in `jobs/06_learned_distances/ood/PLAN.md`.
- **Count of the training data.** The script `jobs/06_learned_distances/ood/train_stats.py` finds no training trajectory with two states six or more cells apart (`jobs/06_learned_distances/ood/train_stats.json`).
- **FourRoom 1 door.** The jobs are `jobs/06_learned_distances/ood/ood1_feeder.sh` and `jobs/06_learned_distances/ood/ood_eval.sbatch`.
- `jobs/06_learned_distances/ood/PLAN.md` gives each task set, its step budget, and whether it is inside the training data.

## Which code makes each claim?

The table in `README.md` ("How do I reproduce each result?") maps every result of the summary to its code and its job scripts.
The following are the entry points.
- **Tasks solved** come from `eval.py` with the `*_l2_seg` configs. The result is `metrics.yaml`, key `success_rate`.
- **The stored set, all lengths against length 2 only,** is measured by `h_jepa/diag_qviz.py`.
- **The direction of length in latent space and the sensitivity of the cost** are measured by `h_jepa/diag_lenaxis2.py` and `h_jepa/diag_lenmech.py`.
- **Best against worst start plans** are compared by `h_jepa/diag_planspread.py`.
- **The start noise, the start mean and the clip box** are split by `h_jepa/diag_startnoise.py`.
- **The flat goal distance far from the goal** is measured by `h_jepa/diag_goaldist.py` and `h_jepa/diag_levelflat.py`.
- Each prediction was filed before its run, in `jobs/*/*_prediction_*.md` (in the folder of the result that it predicts).

## What should a reader know before running anything?

- The job scripts keep the absolute paths of my cluster. Change `HJEPA_HOME` and the Python path before use.
- Training needs a GPU. Planning runs on CPU nodes with `solver.solvers.level1.device=cpu solver.solvers.level2.device=cpu`.
- This repository shares its code base with my CV project. The residual predictor (`--factored_mode resid`) is the contribution of that project. Here it appears only in the combined results.
- The code and the README of the H-JEPA authors are kept. Their README is `docs/HJEPA_upstream.md`.
