# Sections 6 and 7: the residual predictor and the comparison with learned distances

These scripts train learned goal distances and evaluate the planner with them. They produce Fig. 4 to Fig. 6 and the numbers of Sections 6 and 7. In this folder, VTL + residual is the model that the summary calls VTLR.
The heads are in `baselines/distance/` (CRL, QRL, HILP) and `baselines/distance_t2g/` (T2G).
A head enters the planner's score through the `DISTCOST` hook in `h_jepa/hierarchical_solver.py`.

## Which scripts ran on NYU Torch?

| Result | Scripts |
|---|---|
| CRL, QRL and HILP heads on plain (Fig. 4, top) | `pack_eval_dc_dec13.sbatch`, `distbase_prediction_dec11.md`, `litcheck_learned_distance_dec13.md`; heads trained with the kit in `baselines/distance/kit/` |
| T2G, and heads on VTL + residual; Cube and Scene | `t2g/`, `llqrl/`, `bm16/` (`bm16/paired.py` gives the paired intervals, `bm16/MATRIX_status.md` the status), `t2g_both_prediction_dec13.md`, `llqrl_manip_prediction_dec13.md`, `scene_dimension_prediction_dec16.md`, `baseline_matrix_dec16.md` |
| Heads trained on positive pairs only (Fig. 4, outlined bars) | `podist/`, `tdist/`, `stitchpos/` (`stitchpos/FULL_matrix.md` holds all cells), `podist_prediction_dec13.md`, `tdist_prediction_dec13.md`, `stitchpos_prediction_dec16.md` |
| Far goals: AntMaze five cells, FourRoom three doors and one door | `far_tasks_gen.sbatch`, `far_tasks_gen2.sbatch`, `ant_far_tasks.sbatch`, `ood/` (`ood/PLAN.md` gives each task set and its step budget) |
| Beyond the training range: six and seven cells (Fig. 4, bottom left) | `ood/`, `qrl_horizon_prediction_dec13.md`; `ood/train_stats.py` counts the training data |

## Which kits ran on NYU Cloud Bursting?

- `bursting/antood/` evaluates AntMaze goals six and nine cells away.
- `bursting/lewam/` runs LeWM with CEM and the LeWAM policy on our tasks (appendix, "Other planners"). The port is in `baselines/lewam_port/`.
- The kit that trains the CRL, QRL and HILP heads is in `baselines/distance/kit/`.

`stitchpos/` also holds the DROID ranking of the stitched head (`stitchpos/droid_*`); see `../07_droid/`.
