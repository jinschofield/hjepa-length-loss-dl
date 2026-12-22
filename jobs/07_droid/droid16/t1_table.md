=== Task 1: four variants, training seeds 42-47 (droid_seeds_table.py) ===
end distance, mean over planner seeds 1-3 x 16 clips (lower is better)
arm             42      43      44      45      46      47   mean +- 95% (n)
plain        3.005   3.163   2.795   2.873   3.128   3.036   3.000 +- 0.150 (6)
length       2.909   2.928   2.928   2.849   2.667   2.664   2.824 +- 0.133 (6)
residual     2.858   2.906   2.805   2.923   2.577   2.801   2.812 +- 0.132 (6)
both         2.829   2.826   2.996   2.991   2.791   2.814   2.874 +- 0.098 (6)

paired over training seeds (rule: CI below 0 and mean <= -0.10 = better)
length - plain                     mean -0.176  95% [-0.410, +0.058]  n=6  per-seed [-0.096, -0.235, 0.133, -0.023, -0.461, -0.372]  -> no difference established
residual - plain                   mean -0.188  95% [-0.417, +0.040]  n=6  per-seed [-0.146, -0.256, 0.01, 0.051, -0.551, -0.235]  -> no difference established
both - plain                       mean -0.126  95% [-0.368, +0.117]  n=6  per-seed [-0.176, -0.336, 0.201, 0.118, -0.338, -0.222]  -> no difference established
length main effect                 mean -0.057  95% [-0.192, +0.079]  n=6  per-seed [-0.063, -0.157, 0.162, 0.022, -0.124, -0.179]  -> no difference established
residual main effect               mean -0.069  95% [-0.197, +0.059]  n=6  per-seed [-0.114, -0.179, 0.039, 0.096, -0.214, -0.042]  -> no difference established
interaction (both-len-res+plain)   mean +0.238  95% [-0.020, +0.497]  n=6  per-seed [0.066, 0.155, 0.058, 0.091, 0.675, 0.386]  -> no difference established

secondary: clip-level (48 cells = 3 planner seeds x 16 clips, mean over common training seeds)
length     - plain  mean -0.176 +- 0.098  arm wins 67% of cells  (seeds [42, 43, 44, 45, 46, 47])
residual   - plain  mean -0.188 +- 0.123  arm wins 69% of cells  (seeds [42, 43, 44, 45, 46, 47])
both       - plain  mean -0.126 +- 0.115  arm wins 58% of cells  (seeds [42, 43, 44, 45, 46, 47])

recheck (current code vs stored eval.csv, seed 42)
plain    p1: stored 3.3067 recheck 3.3067 diff +0.0000
plain    p2: stored 2.9004 recheck 2.9004 diff +0.0000
plain    p3: stored 2.8076 recheck 2.8076 diff +0.0000
both     p1: stored 2.8565 recheck 2.8564 diff -0.0001
both     p2: stored 2.8068 recheck 2.8108 diff +0.0040
both     p3: stored 2.8226 recheck 2.8317 diff +0.0090
