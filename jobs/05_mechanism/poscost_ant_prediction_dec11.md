# Pre-registration: plain + POSCOST in AntMaze at training seeds 43 and 44 (written Dec 10/11, before any job ran)

Test: replicate the Dec 7 causal test (plain + position score) on two more plain AntMaze models.
- Models: l2o_fixed2_ts43_fd2, l2o_fixed2_ts44_fd2 (evaluation twins, length input held at 2).
- Score hook: h_jepa/hierarchical_solver.py, POSCOST_W=1. Adds 1.0 x (start latent cost / start read-out cost) x read-out distance at level 2.
- Read-outs: ckpts/ant/l2o_fixed2_ts4{3,4}/seed42/pos_probe.pt. They already exist. fit_posprobe.py fitted them on Dec 5 on TRAINING episodes (log logs/pp_ant_25775816.out: R2 train-holdout 0.998 / 0.997, val 0.998 / 0.997). No refit.
- Evaluation: ant_l2_seg config, expert_grid_d3_n50, budget 350, planner seeds 42 43 44 packed on one GPU (tmp/bypass/pack_eval_pc.sbatch). Output results/<twin>/ant_l2_seg_pc1/p4x.
- No other change. No training.

Baselines (unchanged, mean over planner seeds 42/43/44):
- seed 43: plain 44/48/38 = 43.3; length loss 68/76/74 = 72.7
- seed 44: plain 22/20/18 = 20.0; length loss 68/78/60 = 68.7
- seed 42 reference (Dec 7): plain 38/38/50 = 42.0; plain + POSCOST 88/92/82 = 87.3

Prediction (flat-goal-distance account): at EACH seed plain + POSCOST recovers most of the length-loss gain.
- Support: at each seed, gap closed = (POSCOST - plain) / (length loss - plain) >= 0.5, and POSCOST - plain >= +15 points.
  Expected values: seed 43 >= 58, seed 44 >= 45 (near or above length loss).
- Partial: gain >= +15 at one seed only, or gap closed between 0.25 and 0.5 at either seed.
- Refute: gap closed < 0.25 at both seeds (POSCOST within ~7 points of plain at seed 43, ~12 at seed 44), or POSCOST below plain.

## Result (Dec 11, jobs 26265378 / 26265379 on A100 nodes ga038 / ga024)
seed 43: plain 43.3, plain+POSCOST 79.3 (86/80/72), length loss 72.7 -> gap closed 1.22, gain +36.0
seed 44: plain 20.0, plain+POSCOST 83.3 (90/80/80), length loss 68.7 -> gap closed 1.30, gain +63.3
Verdict: SUPPORTED at both seeds.
