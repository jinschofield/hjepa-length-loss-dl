# Going the Distance: Remedying Near-Sightedness in World Models (DS-GA 1008, doctoral track)

This repository holds the code, the job scripts and the report of my Deep Learning course project.
The project studies the upper-level planner of H-JEPA, a two-level JEPA world model that plans in latent space.
The goal distance of this planner reaches a plateau far from the goal, so its plans end far from the goal. I refer to this problem as near-sightedness.
I train the upper level on segments of variable length with a length loss (VTL), and I test why this helps.
I also combine VTL with a residual predictor (VTLR), and I compare VTLR against learned distances.
All numbers in this file come from the summary (`report/summary.pdf`) or from the appendix (`report/appendix.pdf`).

## Where is everything?

| Folder or file | What it holds |
|---|---|
| `report/` | The deliverables (see the next section), their LaTeX sources and the scripts that draw the figures (`report/scripts/`) |
| `h_jepa/` | The H-JEPA code of its authors, with my changes: the length loss, the planner hooks and the diagnostics (`diag_*.py`) |
| `stable_worldmodel/` | The environment and evaluation library that H-JEPA uses |
| `baselines/` | The learned goal distances (`distance/`: CRL, QRL, HILP; `distance_t2g/`: T2G; `distance_droid/`: DROID) and the LeWAM port (`lewam_port/`) |
| `jobs/` | The job scripts, grouped by the section of the summary that they serve (see `jobs/README.md`) |
| `scripts/` | The data collection scripts (`scripts/data/`) and the basic Slurm scripts for training and evaluation (`scripts/slurm_nyu/`) |
| `docs/` | A reading order through the code (`WALKTHROUGH.md`), the literature review, the README of the H-JEPA authors (`HJEPA_upstream.md`) |
| `ENV.md`, `requirements.txt`, `pyproject.toml` | The environment |

### What is in each job folder?

| Folder | Section of the summary |
|---|---|
| `jobs/00_setup/` | Data and environment checks; no reported number |
| `jobs/01_problem/` | Section 1: the plateau of the goal distance |
| `jobs/04_results/` | Section 4: tasks solved (training and evaluation of every model) |
| `jobs/05_mechanism/` | Section 5: causal tests and the duration probe |
| `jobs/06_learned_distances/` | Sections 6 and 7: the residual predictor at far goals, learned distances, goals beyond the training range |
| `jobs/07_droid/` | Section 7 (Fig. 4, bottom right) and the appendix: DROID |

Sections 2 (motivation) and 3 (method) need no runs of their own.
The folder numbers follow an earlier numbering of the sections, in which the comparison with learned distances was Section 6.
Each job folder has a `README.md` that says which figure or claim it produces and on which cluster it ran.

## What are the deliverables?

- `report/summary.pdf` is the 4-page summary.
- `report/talk/slides_6slides_dec21.pdf` and `report/talk/script_6slides_dec21.md` are the 3-minute talk. `report/talk/deck_dec21_src/script_notes.md` gives the source of each number on the slides.
- `report/appendix.pdf` is the supplementary appendix: per-seed tables, the filed predictions with their verdicts, and material omitted for length.

## What does the project find?

The following list follows the order of the summary.

### 1. Problem: a plateau in the goal distance

- The upper-level planner scores a plan by the latent distance from the predicted end of the plan to the goal (the goal distance).
- This distance reaches a plateau far from the goal. One macro-step before the goal, 69-71% of the goal distance is left in AntMaze when 21% of the real distance is left. In FourRoom, these shares are 65-66% and 16% (plain model, three training seeds).
- Two or more macro-steps before the goal, 94% or more of the goal distance is left.
- The plans thus stop short. In real tasks, the first plan of plain leaves 83% (AntMaze) and 77% (FourRoom) of the distance to the goal.

### 2. Motivation: two remedies

- A learned distance can replace the latent cost or add to it. It needs a second model at planning time and negative samples in training.
- I study a remedy inside the world model instead. It changes the training of the upper level. It adds one small head during training, no model at planning time and no negative samples.
- I aim to determine (1) whether variable-length training of the upper level helps the planner reach goals where the distance has reached its plateau, and (2) why it helps.

### 3. Method: VTL

- I train the upper level on segments of random length (1 to 3 blocks, sampled uniformly).
- A length head predicts the length of each segment from the state and the latent action. Its cross-entropy is added to the loss with weight 0.1. This is the length loss.
- The length also enters the predictor as an input. At planning time, the length input is held at 2.
- I call this training VTL (variable-length training with the length loss).
- The baseline, "plain", uses a fixed segment length of 2. The control, "no loss", varies the lengths with head weight 0.
- The released H-JEPA code has neither the length input nor the length head.
- VTLR (written VTL + residual in older files) is VTL together with the residual predictor of my CV project. The residual predictor predicts the change of the state rather than the entire next state.

### 4. Results: tasks solved

The following table gives tasks solved over 3 training seeds x 3 planner seeds x 50 tasks, with 95% hierarchical bootstrap intervals over training seeds and tasks.

| Environment | Plain | VTL | Gain [95% interval] |
|---|---|---|---|
| AntMaze | 35.1% | 64.2% | +29.1 [+9.8, +48.4] |
| FourRoom | 70.0% | 88.7% | +18.7 [+8.0, +30.9] |
| Cube | 43.1% | 49.8% | +6.7 [-1.8, +16.0] |
| Push-T | 39.3% | 37.1% | -2.2 [-10.7, +5.6] |

- The gain is positive at every training seed in AntMaze (+9, +29, +49) and FourRoom (+31, +10, +15).
- With three training seeds, a t-interval over the per-seed gains still includes 0. Thus the consistency across seeds is the stronger evidence.
- The Cube and Push-T intervals include 0.
- In Scene (training seed 42), VTL lowers tasks solved from 49.3% to 40.7% (-8.7 [-16.7, -1.3]).
- The no-loss control solves 43.6% in AntMaze, a gain of 8.4 points. This is less than a third of the gain of VTL.

### 5. Mechanism: causal tests and the duration probe

VTL does not repair the goal distance.
- The curve of the goal distance is the same for plain, no loss and VTL, within 0.03.
- The search changes instead. Its first move, as a share of one real macro-step, grows from 0.42 to 0.87 in AntMaze and from 0.87 to 1.08 in FourRoom.
- In an offline search, the share of first plans that land on the goal grows from 39% to 89% (AntMaze) and from 43% to 87% (FourRoom; appendix, per-seed values).

Two interventions test whether the plateau causes the failures of plain.
- A position read-out added to the score of the plain planner raises tasks solved in AntMaze from 35.1% to 83.3% (three training seeds), above VTL at every seed. In FourRoom, they rise from 66.0% to 100% at every seed (planner seed 42). Note that the read-out uses privileged position labels, so it is a diagnostic rather than a method.
- A VTL model restricted to its own length-2 latent actions loses the gain (planner seed 42). In AntMaze, tasks solved fall from 68% to 14% (training seed 43) and from 68% to 12% (training seed 44), below plain. The run at training seed 42 is pending. In FourRoom (three training seeds), they fall from 91.3% to 70.7%, near plain (66.0%).

Where the problem exists.
- VTL lowers the distance left by the first plan from 83% to 11% in AntMaze and from 77% to 8% in FourRoom.
- In Push-T (22%) and Cube (7%), the first plan of plain already arrives, and VTL changes little.
- The goal distance of Cube has no plateau. That of Push-T has the same plateau as in the mazes, although its plans reach the goal.
- In Push-T, the last two imagined steps of the final plan of plain cover 37-84% of each part of the task (block, angle, pusher). In the mazes, they cover 9-15%. Note that this account was formed after the data were observed.

What VTL teaches the model.
- A linear probe reads the number of blocks of a segment from the start state and the latent action. Its accuracy is 0.997 to 0.999 with the loss, against 0.33 to 0.47 without it (chance is 0.33).
- The one-step prediction error of the upper level is not lower with the loss.
- Thus this test does not show that the knowledge of the duration causes the gain.

The appendix adds results that the summary omits for length (training seed 42 unless stated).
- A privileged cost on the block's position and angle lifts plain in Push-T from 37.3% to 48.7% (+11.3 [+2.7, +20.7]).
- At Push-T goals 200 steps ahead, plain falls to 20.0% and VTL holds 33.3% (+13.3 [+3.3, +22.7]).
- At one door in FourRoom (planner seeds 42 and 43), VTL + residual solves 62% against 84% for plain. VTL alone was not run there.

### 6 and 7. The residual predictor and the comparison with learned distances

In this section, VTL + residual is the model that the summary calls VTLR.

- At far goals, VTL alone does not help (training seed 42). It solves 4.7% in AntMaze (five cells) and 0.7% in FourRoom (three doors), against 8.7% and 1.3% for plain. VTL + residual solves 28.7% at the far goals of AntMaze and 68.0% at those of FourRoom.
- Every method that beats VTL + residual adds a second model at planning time. These methods are four learned distances (CRL, QRL, HILP, T2G) and the position read-out.
- At AntMaze's normal goals, plain with QRL reaches 82% against 64.2% for VTL (three training seeds).
- In AntMaze, one call of the upper-level search takes 2.90 s with QRL and 3.54 s with T2G, against 2.36 s for plain and 1.40 s for VTL.
- Heads trained on positive pairs only use no negative samples, but they are second models too. At the far goals of AntMaze, VTL + residual solves 54.0% with a head trained with an exponential loss, 44.7% with the stitched head and 56.7% with QRL.
- Beyond the training range, QRL composes best. At six and seven cells, plain with QRL solves 58.7% and 72.7%, and VTL + residual with QRL 48.0% and 48.7%. Without a head, plain and VTL + residual stay at 4.7-6.0%.
- Outside navigation, the learned distances give little. In Cube, VTL + residual solves 64.0% against 44.7% for plain with T2G (+19.3 [+9.3, +29.3]). In Scene, no method helps.
- At FourRoom's far goals (appendix), VTL + residual with a learned distance as its only cost solves 99.3% (T2G) and 100% (QRL), against 68.0% alone. Plain with QRL as its only cost solves 87.3%, so VTL + residual adds 12.7 points [+5.3, +22.0] to a learned cost. Plain with T2G as its only cost solves 39.3%.
- The appendix also reports DROID ("Negative Results") and the single-level models.

## Which name in the code is which model?

The code and the result folders keep their internal names.

| Name in the report | Name in the code |
|---|---|
| plain | `l2o_fixed2` |
| VTL | `l2o_rand_uni` |
| VTLR (VTL + residual) | `l2o_fact_uni_resid` |
| residual predictor alone | `l2o_fact_fixed2_resid` |
| no loss (control) | `l2o_rand_uni_nd` |
| VTL without the length input (control) | `l2o_rand_uni_ndi` |

- An environment prefix comes first: none for AntMaze, then `fourroom_`, `pusht_`, `cube_` and `scene_`.
- A training-seed suffix follows: none for seed 42, `_ts43` and `_ts44`.
- The evaluation twin that holds the length at 2 ends in `_fd2`. For example, `fourroom_l2o_rand_uni_ts43_fd2` is VTL in FourRoom at training seed 43.

## How do I reproduce each result?

The following table maps each figure or claim of the summary to the jobs that produce it and to the script that computes or draws it.
Paths in the "Jobs" column are relative to `jobs/`.
A file named `*_prediction_*.md` was filed before its run.

| Figure or claim | Code | Jobs | Analysis or figure script |
|---|---|---|---|
| Fig. 1a, Section 1: plateau of the goal distance (69-71%, 65-66%; 94% at two steps or more) | `h_jepa/diag_farplan.py`, `h_jepa/diag_goaldist.py`, `h_jepa/diag_levelflat.py` | `01_problem/farplan.sbatch`, `01_problem/goaldist.sbatch`, `01_problem/levelflat/levelflat.sbatch`, `01_problem/levelflat_prediction_dec16.md` | `01_problem/farplan_table_dec5.py`, `01_problem/levelflat/levelflat_table.py`; figure: `report/scripts/make_slide_figures.py` |
| Fig. 1b and Fig. 2b: distance left by the first plan (83% and 77%; 11% and 8% with VTL) | `HJEPA_DIAG` log in `h_jepa/hierarchical_solver.py` | `01_problem/pack_diag_eval.sbatch` | `report/scripts/make_slide_figures.py` (reads `results/diag/ambition_l2/`) |
| Fig. 2a, Section 4: tasks solved, plain against VTL, the no-loss control | `h_jepa/train_l3.py`, `h_jepa/eval.py`, `h_jepa/make_forced_dur.py`; configs `h_jepa/config/eval/*_l2_seg.yaml` | `04_results/pack_train.sbatch`, `04_results/make_twin.sbatch`, `04_results/pack_eval_tag.sbatch`, `04_results/cpu_eval_wp.sbatch`; also `scripts/slurm_nyu/` | Intervals: `report/scripts/make_appendix_figures.py`; figure: `report/scripts/make_slide_figures.py` |
| Fig. 2c: first plans in one FourRoom task | - | - | `report/scripts/make_slide_figures.py`; its input file lies outside this repository (see the docstring of the script) |
| Section 5: the first move grows (0.42 to 0.87; 0.87 to 1.08) | `h_jepa/diag_lenmech.py` | `05_mechanism/lenmech.sbatch`, `05_mechanism/lenmech_prediction_dec6.md` | Result files `results/diag/lenmech_{ant,fourroom}_l.json` |
| Fig. 3, left: position read-out on plain | `h_jepa/fit_posprobe.py`, `POSCOST` hook | `05_mechanism/posprobe.sbatch`, `05_mechanism/pack_eval_pc.sbatch`, `05_mechanism/pack_eval_pc_dec11.sbatch`, `04_results/launch_cpu_eval_wp.sh`, `05_mechanism/poscost_ant_prediction_dec11.md` | `report/scripts/make_slide_figures.py` (reads `poscost_ant_dec11.json`, a copy of which is in `05_mechanism/`) |
| Fig. 3, right: VTL with length-2 latent actions only | `h_jepa/save_len2_queue.py`, `QUEUE_OVERRIDE` hook | `05_mechanism/len2queue.sbatch`, `04_results/cpu_eval_wp.sbatch`, `05_mechanism/q2_prediction_dec6.md`, `05_mechanism/q2_ant_prediction_dec6.md` | `report/scripts/make_slide_figures.py` |
| Section 5, "Where the problem exists": distance left after each imagined step (37-84%, 9-15%) | `jobs/01_problem/levelflat/diag_planparts.py` | `01_problem/levelflat/planparts.sbatch`, `01_problem/planparts_prediction_dec17.md` | Result files `results/diag/planparts_*_d17.json` |
| Section 5, "What VTL teaches the model": the duration probe | `h_jepa/diag_reldist.py` | `05_mechanism/reldist/real.sbatch`, `real_ts.sbatch`, `dur_real.sbatch`, `reldist_prediction_dec19.md`, `duration_prediction_dec19.md` | Results: `05_mechanism/reldist/results_ts43_44.md`, `05_mechanism/reldist/duration_results.md` |
| Fig. 4 and Section 7: CRL, QRL and HILP heads | `baselines/distance/`, `DISTCOST` hook | `baselines/distance/kit/` (Cloud Bursting), `06_learned_distances/pack_eval_dc_dec13.sbatch`, `06_learned_distances/distbase_prediction_dec11.md` | Fig. 4 is drawn by the talk deck generator (`report/talk/deck_dec21_src/gen_dl.py`); `report/talk/deck_dec21_src/script_notes.md` gives the source of each value |
| Section 7: T2G; heads on VTL + residual; Cube and Scene | `baselines/distance_t2g/` | `06_learned_distances/t2g/`, `llqrl/`, `bm16/`, `t2g_both_prediction_dec13.md`, `llqrl_manip_prediction_dec13.md`, `scene_dimension_prediction_dec16.md` (all in `06_learned_distances/`) | `06_learned_distances/t2g/table.py`; paired intervals: `06_learned_distances/bm16/paired.py` |
| Section 7: heads trained on positive pairs only | `baselines/distance/heads.py`, `--tdist_weight` in `h_jepa/train_l3.py`, `jobs/06_learned_distances/stitchpos/mine_pairs.py`, `train_stitch.py` | `06_learned_distances/podist/`, `tdist/`, `stitchpos/`, `podist_prediction_dec13.md`, `tdist_prediction_dec13.md`, `stitchpos_prediction_dec16.md` (all in `06_learned_distances/`) | `06_learned_distances/stitchpos/full_matrix.py` (writes `FULL_matrix.md`) |
| Sections 6 and 7: far goals (AntMaze five cells, FourRoom three doors) | config `h_jepa/config/eval/ant_l2_seg_d5.yaml`; FourRoom task file `fourroom_tp35_cross3_goal115_n50_d1.pt` | `06_learned_distances/far_tasks_gen.sbatch`, `06_learned_distances/ood/` | `06_learned_distances/ood/PLAN.md` gives each task set and its step budget |
| Section 7: beyond the training range (six and seven cells) | configs `h_jepa/config/eval/ant_l2_seg_c6.yaml`, `ant_l2_seg_d7.yaml` | `06_learned_distances/ood/`, `06_learned_distances/bursting/antood/`, `06_learned_distances/qrl_horizon_prediction_dec13.md` | `06_learned_distances/ood/train_stats.py` counts the training data |
| Appendix: search time per call | `h_jepa/eval.py` writes `planning_compute.json` in each run folder | The evaluation jobs above | Appendix table "Planning Time per Search Call" |
| Appendix: compute | - | - | Slurm accounting (`sacct`) |

The README of each job folder also lists the jobs behind the appendix results.
These include the single-level models (`jobs/04_results/single_level/`, `jobs/04_results/bursting/`), the further mechanism tests (`jobs/05_mechanism/`), the Push-T pose cost and far goals (`jobs/01_problem/`), LeWM with CEM and LeWAM (`jobs/06_learned_distances/bursting/lewam/`), and DROID (`jobs/07_droid/`).

### How do I rebuild the report?

- `python report/scripts/make_slide_figures.py` draws Fig. 1, Fig. 2 and Fig. 3 of the summary. `make_interaction_figure.py` and `make_env_bars_strip_figure.py` (same folder) draw Fig. 5 and Fig. 6. It writes the plotted values to `report/figures/numbers_slides.json`.
- `python report/scripts/make_appendix_figures.py` draws the appendix figures and computes the bootstrap intervals (`report/figures/appendix_numbers.json`).
- `report/README.md` lists the other figure scripts and the build commands (`tectonic -X compile summary.tex`).
- The figure scripts need the result files of my cluster. The committed figures allow the documents to build without them.

## How do I set up the environment?

`ENV.md` gives the Python version, the main packages and the install command. `requirements.txt` is the full pinned list.
The data are the datasets and task files of the H-JEPA authors (see `docs/HJEPA_upstream.md`). Set `HJEPA_HOME` to the data and checkpoint folder.

## How do I train and evaluate?

Training and evaluation are separate programs.
`train_l3.py` trains one upper level and writes a checkpoint.
`eval.py` loads a checkpoint and a fixed task file, plans, and writes `metrics.yaml`.
The heads and the read-outs are fitted on the training split only, and the validation split is used only for scoring.
Note that the Push-T task sets at 150 and 200 steps are drawn from long training episodes.

I train the upper level on the cached stream of a frozen, pre-trained lower level, as in `jobs/04_results/bursting/ndi/b_ndi.sbatch` and `jobs/04_results/pack_train.sbatch`:

    cd h_jepa
    TRAIN_SEED=42 python train_l3.py --name <name> --seed 42 --mode random --d_min 1 --d_max 3 --hist "1:0.34;2:0.33;3:0.33" \
      --level 2 --config ant_hjepa_l2_seg --pretrained <lower-level ckpt> --cache <train cache> --val_cache <val cache> \
      --out_root <ckpt dir>
    python make_forced_dur.py <name> <name>_fd2 2

The plain baseline replaces the length flags with `--mode fixed --stride 2`.

I evaluate one planner seed per process, as in `jobs/04_results/pack_eval_tag.sbatch` (GPU) and `jobs/04_results/cpu_eval_wp.sbatch` (CPU):

    python eval.py --config-name ant_l2_seg policy=<twin ckpt> seed=42 output.dir=<out dir>

I evaluate with a learned distance by setting the hook variables, as in `jobs/06_learned_distances/pack_eval_dc_dec13.sbatch`:

    DISTCOST=<head.pt> DISTCOST_KIND=qrl DISTCOST_W=1 DISTCOST_POW=2 DISTCOST_LIB=<repo>/baselines/distance/heads.py \
      python eval.py --config-name ant_l2_seg policy=<plain twin ckpt> seed=42 output.dir=<out dir>

I train a head as in `jobs/06_learned_distances/t2g/train.sbatch`:

    python baselines/distance/build_cache.py --model <ckpt> --twin <twin ckpt> --l1 <level-1 cache> --out <latents.pt>
    python baselines/distance/train_heads.py --kind qrl --cache <train latents> --val_cache <val latents> --out <head.pt>

Note that the job scripts keep the absolute paths of my cluster. Set `HJEPA_HOME` and the Python path before use.

## Where does the method live in the code?

- The length head and the length input are in `h_jepa/models/jepa.py`, `JEPA.configure_segmentation` (`dur_head`, `dur_embed`).
- The length loss is in `h_jepa/train_l3.py`, `level3_losses`: the cross-entropy of `dur_head`, weighted by `--dur_loss_weight` (default 0.1).
- Random lengths are set by `--mode random --d_min 1 --d_max 3 --hist ...` (`h_jepa/segmentation.py`, `BoundaryTable.random_lengths`).
- The controls are `--dur_loss_weight 0` (lengths vary, no loss) and `--no_dur_input` (loss, no length input; `ConstDur` in `h_jepa/models/module.py`).
- `h_jepa/make_forced_dur.py` makes the evaluation twin (`<name>_fd2`) that holds the length at 2.
- The planner hooks are environment variables read in `h_jepa/hierarchical_solver.py`. All are off by default.
  1. `QUEUE_OVERRIDE` and `QUEUE_OVERRIDE_PARTS` swap the stored set.
  2. `POSCOST` adds a position or pose read-out (`h_jepa/fit_posprobe.py`, `jobs/01_problem/levelflat/fit_pusht_poseprobe.py`).
  3. `DISTCOST` adds a learned distance, and `DISTCOST_ONLY=1` makes it the only cost.
  4. `HJEPA_DIAG` logs each top-level plan.
- The single-level variable-length model uses `h_jepa/main_hjepa.py` with `h_jepa/config/train/ant_lewm_seg1_rf.yaml` or `pusht_lewm_seg1_rf.yaml`.
- `docs/WALKTHROUGH.md` is a reading order through this code with line numbers.

## How do I test composition?

I test whether plans built from short pieces reach goals beyond the range of one training trajectory.
- The far-goal sets are AntMaze goals five, six and seven cells away and FourRoom goals three doors away.
- OGBench's stitch trajectories span at most four cells, so the AntMaze far goals need pieces joined.
- Note that my own count (`jobs/06_learned_distances/ood/train_stats.py`, `train_stats.json`) uses the maze-path distance between any two states of one training trajectory. It finds no trajectory with a pair six or more cells apart.
- The FourRoom door levels are inside the training data, so I treat them as a difficulty curve rather than an out-of-distribution test.
- `jobs/06_learned_distances/ood/PLAN.md` gives each task set, its step budget, and whether it is inside the training data.
- The repository also holds a nine-cell AntMaze task set (`h_jepa/config/eval/ant_*_c9.yaml`). The summary does not report it. The appendix does.

## Which seeds do I use?

- The training seeds are 42, 43 and 44. `train_l3.py` seeds its generators from the environment variable `TRAIN_SEED` (default: `--seed`), and the run names carry the seed (`_ts43`, `_ts44`; no suffix is seed 42).
- The planner seeds are 42, 43 and 44. `eval.py` takes `seed=`, and each output folder carries it (`p42`, `p43`, `p44`).
- Each run folder holds its `eval_config.yaml` (with the seed), its `metrics.yaml` (`success_rate` and the per-task `episode_successes`) and its `planning_compute.json`.
- Results at one training seed are marked as such in the summary and in this file.

## What is the diff against the released H-JEPA code?

`git diff 840e76b -- h_jepa stable_worldmodel` gives the diff, where `840e76b` is the last commit of the H-JEPA authors.
The method itself is in three files: `h_jepa/models/jepa.py`, `h_jepa/segmentation.py` and `h_jepa/train_l3.py`.
The planner hooks are in `h_jepa/hierarchical_solver.py`.
The folders `baselines/`, `jobs/`, `report/` and `docs/` are mine, except `docs/HJEPA_upstream.md` and `docs/assets/`, which come from the H-JEPA authors.

## How much compute does the project use?

- VTL adds one small MLP head and a cross-entropy term during training. Its planning cost equals that of plain, as the length is held at 2.
- Each learned distance adds a trained head and one head forward pass per candidate per search step. All 12 CRL, QRL and HILP heads (3 kinds x 4 models) trained in one packed job of 5.4 A100-hours.
- Research runs use NYU Torch (A100, L40S, H200): about 600 GPU-hours in December, shared with my CV project.
- Course runs use NYU Cloud Bursting (A100 40 GB): 232.7 GPU-hours by Slurm's counter.
- Training uses mixed precision (bfloat16 autocast in `h_jepa/train_l3.py`). I pack three evaluation processes on one GPU (`jobs/04_results/pack_eval_tag.sbatch`).

## What does this project share with my CV project?

The two projects share the code base, the environments and the evaluation harness.
The contribution of this project is VTL, its causal tests, and the comparison with learned distances.
The residual predictor (`--factored_mode resid`) is the contribution of my CV project.
It appears here only in VTLR, and Section 6 of the summary tests how it interacts with VTL.

## History and credit

The base is the H-JEPA code of its authors, https://github.com/kevinghst/H-JEPA (MIT license).
Their README is kept as `docs/HJEPA_upstream.md`, and their commits come first in the history.
My commits up to the 10 November snapshot follow with their original dates.
I committed the later work from 8 December onward, and each of those messages names the work or the result that its files support.
No commit date is changed.

## Statement of contributions and use of AI

The summary states the following.
"Claude Code was used as an aid, such as for coding and drafting."
I did this project alone.
