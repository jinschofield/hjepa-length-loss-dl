# FourRoom far (3 doors) follow-ups (Dec 17 2026)

Pre-registration: /scratch/js16012/tmp/bypass/t2g_both_prediction_dec13.md (Dec 17 block). 50 tasks, planner seeds 42/43/44, success %. Paired bootstrap over tasks (10,000 resamples), difference in points with a 95% interval; * = interval excludes 0.

## Cells

| cell | mean (planner 42/43/44) | path |
|---|---|---|
| both, no head | 68.0 (74/60/70) | `/scratch/js16012/hjepa_home/results/fourroom_l2o_fact_uni_resid_fd2/cpu_c3` |
| both + QRL added (w 1, pow 2) | 62.7 (58/58/72) | `/scratch/js16012/hjepa_home/results/fourroom_l2o_fact_uni_resid_fd2/far_c3_dc_qrl` |
| both + T2G replace (pow 1) | 99.3 (100/100/98) | `/scratch/js16012/hjepa_home/results/fourroom_l2o_fact_uni_resid_fd2/far_c3_dc_t2g` |
| A1 both + QRL replace, pow 1 | 100.0 (100/100/100) | `/scratch/js16012/hjepa_home/results/fourroom_l2o_fact_uni_resid_fd2/far_c3_dc_qrl_rp1` |
| A2 both + QRL replace, pow 2 | not finished | `/scratch/js16012/hjepa_home/results/fourroom_l2o_fact_uni_resid_fd2/far_c3_dc_qrl_rp2` |
| plain, no head | 1.3 (2/2/0) | `/scratch/js16012/hjepa_home/results/fourroom_l2o_fixed2_fd2/cpu_c3` |
| plain + QRL added (Bursting) | 45.3 (48/42/46) | `/scratch/js16012/burst_results/fourroom_l2o_fixed2_fd2/far_c3_dc_qrl` |
| plain + T2G replace | 39.3 (40/40/38) | `/scratch/js16012/hjepa_home/results/fourroom_l2o_fixed2_fd2/far_c3_dc_t2g` |
| A3 plain + QRL replace, pow 1 | not finished | `/scratch/js16012/hjepa_home/results/fourroom_l2o_fixed2_fd2/far_c3_dc_qrl_rp1` |
| ts43 both, no head | not finished | `/scratch/js16012/hjepa_home/results/fourroom_l2o_fact_uni_resid_ts43_fd2/far_c3` |
| ts43 both + T2G replace | not finished | `/scratch/js16012/hjepa_home/results/fourroom_l2o_fact_uni_resid_ts43_fd2/far_c3_dc_t2g` |
| ts43 plain, no head | 1.3 (2/2/0) | `/scratch/js16012/burst_results/fourroom_l2o_fixed2_ts43_fd2/far_c3` |
| ts43 plain + T2G replace | not finished | `/scratch/js16012/hjepa_home/results/fourroom_l2o_fixed2_ts43_fd2/far_c3_dc_t2g` |
| ts44 both, no head | 70.7 (68/70/74) | `/scratch/js16012/burst_results/fourroom_l2o_fact_uni_resid_ts44_fd2/far_c3` |
| ts44 both + T2G replace | not finished | `/scratch/js16012/hjepa_home/results/fourroom_l2o_fact_uni_resid_ts44_fd2/far_c3_dc_t2g` |
| ts44 plain, no head | 0.0 (0/0/0) | `/scratch/js16012/burst_results/fourroom_l2o_fixed2_ts44_fd2/far_c3` |
| ts44 plain + T2G replace | not finished | `/scratch/js16012/hjepa_home/results/fourroom_l2o_fixed2_ts44_fd2/far_c3_dc_t2g` |

## Paired comparisons

| comparison | difference |
|---|---|
| (A1 both + QRL replace, pow 1) - (both + QRL added (w 1, pow 2)) | +37.3 [+27.3, +47.3] * |
| (both + T2G replace (pow 1)) - (A1 both + QRL replace, pow 1) | -0.7 [-2.0, +0.0] |
| (A2 both + QRL replace, pow 2) - (A1 both + QRL replace, pow 1) | not finished |
| (A2 both + QRL replace, pow 2) - (both + QRL added (w 1, pow 2)) | not finished |
| (A1 both + QRL replace, pow 1) - (both, no head) | +32.0 [+22.0, +41.3] * |
| (A3 plain + QRL replace, pow 1) - (plain + QRL added (Bursting)) | not finished |
| (A3 plain + QRL replace, pow 1) - (plain + T2G replace) | not finished |
| (A1 both + QRL replace, pow 1) - (A3 plain + QRL replace, pow 1) | not finished |
| (ts43 both + T2G replace) - (ts43 plain + T2G replace) | not finished |
| (ts44 both + T2G replace) - (ts44 plain + T2G replace) | not finished |
| (ts43 both + T2G replace) - (ts43 both, no head) | not finished |
| (ts44 both + T2G replace) - (ts44 both, no head) | not finished |
