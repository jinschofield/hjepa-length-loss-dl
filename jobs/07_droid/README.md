# DROID (appendix only)

These scripts compare plain, VTL, the residual predictor and learned distances on the real-robot data of DROID.
The current summary does not report DROID. The appendix does ("Negative Results", DROID).
They ran on NYU Torch.

- `droid16/` holds the DROID heads, their ranking tables and the planning runs.
- `pack_droid_eval.sbatch` and `launch_droid_seeds_dec14.sh` run the open-loop evaluations at six training seeds.
- `droid_seeds_table.py` and `droid_seeds_table.sbatch` print the table.
- The filed predictions are `droid_distance_prediction_dec13.md`, `droid_seeds_prediction_dec14.md` and `droid_strengthen_prediction_dec16.md`.
- The heads are in `baselines/distance_droid/`. The stitched head on DROID is in `../06_learned_distances/stitchpos/` (`droid_stitch.py`, `sp_droid*.sbatch`, `droid_planner_table.md`).
