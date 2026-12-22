# Section 1: the plateau of the goal distance

These scripts measure the problem: the goal distance of the upper-level planner is flat far from the goal, and the first plan ends far from the goal.
They ran on NYU Torch.

| Result | Scripts |
|---|---|
| Goal distance against real distance on expert trips, k steps before the goal (Section 1; Fig. 1a) | `farplan.sbatch` (`h_jepa/diag_farplan.py`), `goaldist.sbatch` (`h_jepa/diag_goaldist.py`), tables `farplan_table_dec5.py`, `farplan_join_dec5.py` |
| The same curve for each level of the hierarchy, and for Push-T and Cube (Fig. 1a; Section 5, "Where the problem exists") | `levelflat/levelflat.sbatch` (`h_jepa/diag_levelflat.py`), `levelflat/levelflat_table.py`, `levelflat_prediction_dec16.md`, `levelflat_pusht_block_prediction_dec17.md` |
| Offline first plans that land on the goal (appendix) | `farplan2.sbatch`, `farplan3.sbatch`, `farplan2_table_dec5.py`, `farplan3_table_dec5.py`, `farplan2_prediction_dec5.md` |
| Distance left by the first plan in real tasks (Fig. 1b, Fig. 2b) | `pack_diag_eval.sbatch` (evaluation with the `HJEPA_DIAG` log); `report/scripts/make_slide_figures.py` reads the logs |
| Distance left after each imagined step of the final plan (Section 5, "Where the problem exists") | `levelflat/planparts.sbatch` (`levelflat/diag_planparts.py`), `levelflat/goalparts.sbatch`, `planparts_prediction_dec17.md`, `goalparts_prediction_dec17.md` |
| Push-T pose cost and Push-T far goals (appendix) | `levelflat/poseprobe.sbatch`, `levelflat/pack_eval_pose.sbatch`, `pusht_posecost_prediction_dec17.md`, `pusht_far.py`, `pusht_far*.sbatch` |
| Distance left by the plan of the lower level (appendix) | `l1_reach_wp.sbatch` (`h_jepa/diag_l1_reach_wp.py`) |
| Distance outside navigation (appendix, filed prediction) | `timedist.sbatch`, `timedist_prediction_dec6.md` |
| First-plan logs of earlier runs | `wp_first.*`, `wp_first_probe_dec5.py`, `len_probe_dec5.py` |
