| planner (FULL model) | seed 42 | seed 43 | seed 44 | mean | seeds |
|---|---|---|---|---|---|
| both, no head (DROID agent) | 2.829 | 2.826 | 2.996 | 2.884 | 3 |
| both + stitched (sp_exp) | 2.809 | 2.611 | 2.959 | 2.793 | 3 |
| both + podexp (no stitching) | 2.912 | 2.723 | 3.039 | 2.891 | 3 |
| both + QRL | 2.719 | 2.585 | 2.801 | 2.702 | 3 |
| both + podreg | 2.726 | 2.827 | 2.936 | 2.829 | 3 |

Paired difference to 'both, no head' per training seed (negative = head helps):
- both + stitched (sp_exp): -0.019, -0.216, -0.037 | mean -0.091 (3 seeds)
- both + podexp (no stitching): +0.083, -0.104, +0.044 | mean +0.008 (3 seeds)
- both + QRL: -0.110, -0.241, -0.194 | mean -0.182 (3 seeds)
- both + podreg: -0.103, +0.000, -0.060 | mean -0.054 (3 seeds)

Reference (DROID agent, t4_table.md, plain model): plain 2.988, both 2.884, plain + podreg 2.893, plain + qrl 2.987. Seed-to-seed 95% half-width there: 0.24-0.46.
