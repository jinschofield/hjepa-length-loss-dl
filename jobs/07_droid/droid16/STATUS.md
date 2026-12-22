# droid16 status (2026-12-17 07:28:16 EST)

Pre-registration: /scratch/js16012/tmp/bypass/droid_strengthen_prediction_dec16.md. Tables: `code/rank_table.py main|ood` (login node), `table_cpu.sbatch` (Tasks 1 and 4).

## DISTCOST planner-cost path on the DROID eval: WORKS (yes)

Evidence: logs/d16_t4_ev42_26897909.out. The 1-clip GPU smoke printed the hook lines `distance head: qrl ... encoder hash 0d20f387...` and `distance cost: level 2 weight 1.0 pow 2.0 only 0 | goal cost mean 713.7 | start-goal head distance 4.214 | head term mean 223.9 | shapes (1, 4) (1, 4)`, then wrote eval.csv. check_head.py: head hash = twin level-2 encoder hash, input 384-d, level 2 stride 3 window 1, gradient reaches the plan end. Needs: head trained on the planner model's own level-2 latents (plan/cache, plan/heads), `DISTCOST_LIB=/scratch/js16012/baselines/distance_droid/code/heads.py`, checkpoint with `enc_hash` (code/train_droid_ood.py writes it; the unchanged train_droid.py does not, and the hook then fails with KeyError). Launcher: t4_eval.sbatch.

## Task 1: end distance, four variants, training seeds 42-47 (lower is better)

| row | seeds done | value (per seed ; mean) | job (queue state) | state |
|---|---|---|---|---|
| plain | 42,43,44,45,46,47 | 3.005 / 3.163 / 2.795 / 2.873 / 3.128 / 3.036 ; mean 3.000 | 26874830 (ended) | complete |
| length loss | 42,43,44,45,46,47 | 2.909 / 2.928 / 2.928 / 2.849 / 2.667 / 2.664 ; mean 2.824 | 26874831 (ended) | complete |
| residual | 42,43,44,45,46,47 | 2.858 / 2.906 / 2.805 / 2.923 / 2.577 / 2.801 ; mean 2.812 | 26874714, 26874829 (ended) | complete |
| both (ours) | 42,43,44,45,46,47 | 2.829 / 2.826 / 2.996 / 2.991 / 2.791 / 2.814 ; mean 2.874 | 26874832 (ended) | complete |

## Task 4: end distance, plain planner + learned-distance head in the level-2 cost (added, weight 1, POW 2), training seeds 42-44

| row | seeds done | value (per seed ; mean) | job (queue state) | state |
|---|---|---|---|---|
| plain (reference) | 42,43,44 | 3.005 / 3.163 / 2.795 ; mean 2.988 | - | complete |
| both, ours (reference) | 42,43,44 | 2.829 / 2.826 / 2.996 ; mean 2.884 | - | complete |
| plain + qrl | 42,43,44 | 3.039 / 2.969 / 2.951 ; mean 2.987 | 26897909 (ended), 26908400 (ended), 26908401 (ended) | complete |
| plain + crl | 42,43,44 | 3.160 / 3.070 / 2.966 ; mean 3.065 | 26897909 (ended), 26908400 (ended), 26908401 (ended) | complete |
| plain + t2g | 42,43,44 | 2.951 / 3.295 / 2.889 ; mean 3.045 | 26897909 (ended), 26908400 (ended), 26908401 (ended) | complete |
| plain + podreg | 42,43,44 | 2.929 / 3.041 / 2.710 ; mean 2.893 | 26897909 (ended), 26908400 (ended), 26908401 (ended) | complete |
| plain + hilp | 42,43,44 | 2.944 / 3.297 / 2.831 ; mean 3.024 | 26897909 (ended), 26908400 (ended), 26908401 (ended) | complete |
| plain + t2g native (head only, POW 1) | 42,43,44 | 2.777 / 3.113 / 2.838 ; mean 2.910 | 26897909 (ended), 26908400 (ended), 26908401 (ended) | complete |

## Task 2: ranking, anch 33-128 (goal-anchored Spearman), head seeds 42-44, 64 validation episodes

| row | seeds done | value (per seed ; mean) | job (queue state) | state |
|---|---|---|---|---|
| pca16 / qrl | 42,43,44 | 0.136 / 0.111 / 0.126 ; mean 0.124 | 26897905 (ended), 26897906 (ended), 26897907 (ended), fill 26910084 (ended) | complete |
| pca16 / crl | 42,43,44 | 0.175 / 0.202 / 0.150 ; mean 0.176 | as above | complete |
| pca16 / t2g | 42,43,44 | 0.284 / 0.267 / 0.278 ; mean 0.276 | as above | complete |
| pca16 / hilp | 42,43,44 | 0.221 / 0.220 / 0.234 ; mean 0.225 | as above | complete |
| pca16 / podsig | 42,43,44 | 0.095 / 0.039 / 0.096 ; mean 0.077 | as above | complete |
| pca16 / podreg | 42,43,44 | 0.296 / 0.336 / 0.328 ; mean 0.320 | as above | complete |
| pca64 / qrl | 42,43,44 | 0.149 / 0.158 / 0.114 ; mean 0.141 | as above | complete |
| pca64 / crl | 42,43,44 | 0.157 / 0.129 / 0.145 ; mean 0.144 | as above | complete |
| pca64 / t2g | 42,43,44 | 0.286 / 0.281 / 0.278 ; mean 0.282 | as above | complete |
| pca64 / hilp | 42,43,44 | 0.266 / 0.264 / 0.282 ; mean 0.271 | as above | complete |
| pca64 / podsig | 42,43,44 | 0.104 / 0.098 / 0.165 ; mean 0.122 | as above | complete |
| pca64 / podreg | 42,43,44 | 0.350 / 0.380 / 0.356 ; mean 0.362 | as above | complete |
| full / qrl | 42,43,44 | 0.095 / 0.116 / 0.116 ; mean 0.109 | as above | complete |
| full / crl | 42,43,44 | 0.156 / 0.116 / 0.126 ; mean 0.133 | as above | complete |
| full / t2g | 42,43,44 | 0.279 / 0.298 / 0.285 ; mean 0.287 | as above | complete |
| full / hilp | 42,43,44 | 0.253 / 0.268 / 0.267 ; mean 0.263 | as above | complete |
| full / podsig | 42,43,44 | 0.092 / 0.129 / 0.097 ; mean 0.106 | as above | complete |
| full / podreg | 42,43,44 | 0.383 / 0.415 / 0.395 ; mean 0.398 | as above | complete |
| hist4 / qrl | 42,43,44 | 0.111 / 0.090 / 0.141 ; mean 0.114 | as above | complete |
| hist4 / crl | 42,43,44 | 0.171 / 0.143 / 0.132 ; mean 0.148 | as above | complete |
| hist4 / t2g | 42,43,44 | 0.299 / 0.297 / 0.287 ; mean 0.294 | as above | complete |
| hist4 / hilp | 42,43,44 | 0.310 / 0.297 / 0.305 ; mean 0.304 | as above | complete |
| hist4 / podsig | 42,43,44 | 0.132 / 0.173 / 0.094 ; mean 0.133 | as above | complete |
| hist4 / podreg | 42,43,44 | 0.466 / 0.469 / 0.448 ; mean 0.461 | as above | complete |
| nuis1536 / qrl | 42,43,44 | 0.068 / 0.067 / 0.092 ; mean 0.076 | as above | complete |
| nuis1536 / crl | 42,43,44 | 0.085 / 0.126 / 0.123 ; mean 0.111 | as above | complete |
| nuis1536 / t2g | 42,43,44 | 0.177 / 0.172 / 0.178 ; mean 0.176 | as above | complete |
| nuis1536 / hilp | 42,43,44 | 0.212 / 0.222 / 0.212 ; mean 0.215 | as above | complete |
| nuis1536 / podsig | 42,43,44 | 0.044 / 0.040 / 0.042 ; mean 0.042 | as above | complete |
| nuis1536 / podreg | 42,43,44 | 0.322 / 0.320 / 0.330 ; mean 0.324 | as above | complete |
| l2 / qrl | 42,43,44 | 0.137 / 0.121 / 0.124 ; mean 0.127 | as above | complete |
| l2 / crl | 42,43,44 | 0.148 / 0.111 / 0.149 ; mean 0.136 | as above | complete |
| l2 / t2g | 42,43,44 | 0.277 / 0.287 / 0.273 ; mean 0.279 | as above | complete |
| l2 / hilp | 42,43,44 | 0.257 / 0.225 / 0.256 ; mean 0.246 | as above | complete |
| l2 / podsig | 42,43,44 | 0.096 / 0.083 / 0.099 ; mean 0.093 | as above | complete |
| l2 / podreg | 42,43,44 | 0.374 / 0.382 / 0.341 ; mean 0.366 | as above | complete |

Known gap: nuis1536 podreg s43 and nuis1536 t2g s44 ran out of GPU memory at start-up (six concurrent 1536-d heads on a 44 GB L40S; the Dec 13 runs used five). Rerun = d16_t2_fill, two processes.

## Task 3: held-out labs (CLVR, IPRL, RAD, RPL), anch 33-128 on ID validation -> OOD, head seeds 42-44

| row | seeds done | ID (per seed) | OOD (per seed) | job (queue state) | state |
|---|---|---|---|---|---|
| full / latent L2 (no training) | 42 | 0.378 | 0.336 | 26897910 (ended), 26897911 (ended), 26897946 (ended) | complete |
| full / qrl | 42,43,44 | 0.131 / 0.163 / 0.159 | 0.137 / 0.145 / 0.158 | as above | complete |
| full / crl | 42,43,44 | 0.184 / 0.159 / 0.160 | 0.185 / 0.220 / 0.170 | as above | complete |
| full / t2g | 42,43,44 | 0.360 / 0.346 / 0.352 | 0.280 / 0.291 / 0.286 | as above | complete |
| full / hilp | 42,43,44 | 0.301 / 0.323 / 0.298 | 0.253 / 0.254 / 0.245 | as above | complete |
| full / podsig | 42,43,44 | 0.137 / 0.093 / 0.141 | 0.139 / 0.123 / 0.114 | as above | complete |
| full / podreg | 42,43,44 | 0.361 / 0.351 / 0.366 | 0.243 / 0.241 / 0.275 | as above | complete |
| l2 / latent L2 (no training) | 42 | 0.365 | 0.328 | 26897910 (ended), 26897911 (ended), 26897946 (ended) | complete |
| l2 / qrl | 42,43,44 | 0.130 / 0.127 / 0.135 | 0.107 / 0.124 / 0.102 | as above | complete |
| l2 / crl | 42,43,44 | 0.140 / 0.150 / 0.133 | 0.173 / 0.163 / 0.179 | as above | complete |
| l2 / t2g | 42,43,44 | 0.322 / 0.325 / 0.337 | 0.269 / 0.265 / 0.279 | as above | complete |
| l2 / hilp | 42,43,44 | 0.272 / 0.270 / 0.265 | 0.244 / 0.234 / 0.238 | as above | complete |
| l2 / podsig | 42,43,44 | 0.133 / 0.146 / 0.139 | 0.118 / 0.103 / 0.157 | as above | complete |
| l2 / podreg | 42,43,44 | 0.344 / 0.352 / 0.385 | 0.260 / 0.242 / 0.292 | as above | complete |
