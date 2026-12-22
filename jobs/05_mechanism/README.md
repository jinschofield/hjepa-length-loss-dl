# Section 5: mechanism

These scripts test why VTL helps. They produce Fig. 3 and the numbers of Section 5.
They ran on NYU Torch.

| Result | Scripts |
|---|---|
| The first move grows (Section 5) | `lenmech.sbatch` (`h_jepa/diag_lenmech.py`), `lenmech_prediction_dec6.md` |
| A position read-out on plain (Fig. 3, left) | `posprobe.sbatch` (`h_jepa/fit_posprobe.py`), `pack_eval_pc.sbatch`, `pack_eval_pc_dec11.sbatch`, `pc_smoke.sbatch`, `poscost_ant_prediction_dec11.md`, `poscost_ant_dec11.json` |
| VTL with its length-2 latent actions only (Fig. 3, right) | `len2queue.sbatch` (`h_jepa/save_len2_queue.py`), `q2_prediction_dec6.md`, `q2_ant_prediction_dec6.md`; the evaluations use `../04_results/cpu_eval_wp.sbatch` with `QUEUE_OVERRIDE` |
| The duration probe (Section 5, "What VTL teaches the model") | `reldist/` (`h_jepa/diag_reldist.py`): `real.sbatch`, `real_ts.sbatch` (probe), `dur_real.sbatch` (duration tests), `reldist_prediction_dec19.md`, `duration_prediction_dec19.md`, results in `results_ts43_44.md` and `duration_results.md` |
| Parts of the stored set: start mean, start noise, clip box (appendix) | `q2parts_*`, `launch_q2parts.sh`, `q2parts_prediction_dec7.md`, `q2parts_table.py`; `startnoise*.sbatch`, `startnoise_*_table.py`, `startnoise_prediction_dec6.md` |
| Stored set and stored moves (appendix) | `qviz.sbatch`, `qviz_cs.sbatch` (`h_jepa/diag_qviz.py`); `lenmech_k.sbatch`, `diag_lenmech_k.py`, `build_evaltraj_pc.*`, `lenmech_pusht_cube_prediction_dec10.md` |
| Spread of the candidate plans (appendix) | `planspread.sbatch`, `planspread_cs.sbatch`, `planspread_table.py`, `planspread_prediction_dec7.md` |
| Length in the latent action (appendix) | `lenaxis.sbatch`, `lenaxis2.sbatch`, `lenaxis2_table.py`, `lenaxis_prediction_dec6.md`, `durmech.sbatch`, `durmech_table_dec5.py`, `distdecode.sbatch`, `distdecode_prediction_dec5.md` |
| Reach rate of the first subgoal (appendix) | `lenreach/`, `lenloss_reach_prediction_dec10.md` |
| Plain with the stored set of VTL (appendix) | `swap_xenv/` |
| Predictor error and planning landscape (appendix) | `predacc.sbatch`, `predacc_dec11.py`, `predacc_table.py`, `predacc_dec11.json`, `predacc_prediction_dec11.md`; `landscape.sbatch`, `landscape_dec11.py`, `landscape_table.py`, `landscape_dec11.json`, `landscape_prediction_dec11.md` |

`step_run.sh` runs one of these diagnostics inside a running allocation.
`report/scripts/make_slide_figures.py` draws Fig. 3.
