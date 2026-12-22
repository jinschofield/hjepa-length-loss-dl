=== Task 4: learned distance as the planner cost ===
end distance, mean over planner seeds 1-3 x 16 clips (lower is better); training seeds 42-44

| planner | seed 42 | seed 43 | seed 44 | mean | 95% half-width (n) | xyz | orientation | closure |
|---|---|---|---|---|---|---|---|---|
| plain | 3.005 | 3.163 | 2.795 | 2.988 | 0.458 (3) | 0.170 | 1.666 | 1.152 |
| length | 2.909 | 2.928 | 2.928 | 2.922 | 0.027 (3) | 0.179 | 1.637 | 1.106 |
| residual | 2.858 | 2.906 | 2.805 | 2.857 | 0.126 (3) | 0.158 | 1.654 | 1.045 |
| both (ours) | 2.829 | 2.826 | 2.996 | 2.884 | 0.241 (3) | 0.163 | 1.736 | 0.984 |
| plain + qrl | 3.039 | 2.969 | 2.951 | 2.987 | 0.116 (3) | 0.195 | 1.597 | 1.195 |
| plain + crl | 3.160 | 3.070 | 2.966 | 3.065 | 0.241 (3) | 0.197 | 1.681 | 1.188 |
| plain + t2g | 2.951 | 3.295 | 2.889 | 3.045 | 0.543 (3) | 0.169 | 1.672 | 1.204 |
| plain + podreg | 2.929 | 3.041 | 2.710 | 2.893 | 0.418 (3) | 0.175 | 1.629 | 1.088 |
| plain + hilp | 2.944 | 3.297 | 2.831 | 3.024 | 0.604 (3) | 0.178 | 1.675 | 1.171 |
| plain + t2g (native: head only, pow 1) | 2.777 | 3.113 | 2.838 | 2.910 | 0.444 (3) | 0.181 | 1.629 | 1.099 |

per planner seed (p1 / p2 / p3):
  plain                                      seed 42: 3.307 / 2.900 / 2.808
  plain                                      seed 43: 3.223 / 3.207 / 3.058
  plain                                      seed 44: 2.791 / 2.504 / 3.090
  length                                     seed 42: 3.005 / 2.762 / 2.961
  length                                     seed 43: 3.011 / 2.794 / 2.979
  length                                     seed 44: 3.011 / 2.904 / 2.869
  residual                                   seed 42: 2.975 / 2.885 / 2.715
  residual                                   seed 43: 2.846 / 2.853 / 3.020
  residual                                   seed 44: 2.826 / 2.896 / 2.692
  both (ours)                                seed 42: 2.857 / 2.807 / 2.823
  both (ours)                                seed 43: 2.911 / 2.793 / 2.776
  both (ours)                                seed 44: 2.993 / 3.125 / 2.870
  plain + qrl                                seed 42: 3.069 / 3.038 / 3.012
  plain + qrl                                seed 43: 3.064 / 2.931 / 2.912
  plain + qrl                                seed 44: 3.073 / 2.817 / 2.964
  plain + crl                                seed 42: 3.169 / 3.237 / 3.074
  plain + crl                                seed 43: 3.214 / 3.143 / 2.853
  plain + crl                                seed 44: 3.010 / 2.830 / 3.057
  plain + t2g                                seed 42: 2.970 / 2.923 / 2.962
  plain + t2g                                seed 43: 3.319 / 3.242 / 3.324
  plain + t2g                                seed 44: 2.919 / 2.847 / 2.900
  plain + podreg                             seed 42: 2.913 / 2.839 / 3.034
  plain + podreg                             seed 43: 3.084 / 3.100 / 2.938
  plain + podreg                             seed 44: 2.770 / 2.775 / 2.584
  plain + hilp                               seed 42: 3.127 / 2.996 / 2.708
  plain + hilp                               seed 43: 3.333 / 3.235 / 3.324
  plain + hilp                               seed 44: 3.026 / 2.766 / 2.701
  plain + t2g (native: head only, pow 1)     seed 42: 2.837 / 2.755 / 2.740
  plain + t2g (native: head only, pow 1)     seed 43: 3.238 / 3.204 / 2.897
  plain + t2g (native: head only, pow 1)     seed 44: 2.873 / 2.822 / 2.819

Does the head help the plain planner?

| contrast (first - second) | mean | 95% paired t | n seeds | per seed | verdict (registered rule) | clip level (48 cells) |
|---|---|---|---|---|---|---|
| plain + qrl - plain | -0.001 | [-0.443, +0.441] | 3 | [0.035, -0.194, 0.156] | no difference established | -0.001 +- 0.136, first wins 48% |
| plain + crl - plain | +0.078 | [-0.290, +0.445] | 3 | [0.155, -0.093, 0.171] | no difference established | +0.078 +- 0.142, first wins 40% |
| plain + t2g - plain | +0.057 | [-0.186, +0.301] | 3 | [-0.054, 0.132, 0.094] | no difference established | +0.057 +- 0.142, first wins 52% |
| plain + podreg - plain | -0.095 | [-0.155, -0.034] | 3 | [-0.076, -0.122, -0.085] | no difference established | -0.095 +- 0.134, first wins 54% |
| plain + hilp - plain | +0.036 | [-0.206, +0.279] | 3 | [-0.061, 0.134, 0.036] | no difference established | +0.036 +- 0.135, first wins 48% |
| plain + t2g (native: head only, pow 1) - plain | -0.078 | [-0.420, +0.264] | 3 | [-0.227, -0.05, 0.043] | no difference established | -0.078 +- 0.160, first wins 69% |

Ours against the plain planner with a head

| contrast (first - second) | mean | 95% paired t | n seeds | per seed | verdict (registered rule) | clip level (48 cells) |
|---|---|---|---|---|---|---|
| both (ours) - plain | -0.104 | [-0.789, +0.581] | 3 | [-0.176, -0.336, 0.201] | no difference established | -0.104 +- 0.185, first wins 60% |
| both (ours) - plain + qrl | -0.103 | [-0.431, +0.226] | 3 | [-0.211, -0.142, 0.045] | no difference established | -0.103 +- 0.163, first wins 48% |
| both (ours) - plain + crl | -0.181 | [-0.650, +0.287] | 3 | [-0.331, -0.243, 0.03] | no difference established | -0.181 +- 0.194, first wins 62% |
| both (ours) - plain + t2g | -0.161 | [-0.881, +0.559] | 3 | [-0.123, -0.468, 0.107] | no difference established | -0.161 +- 0.196, first wins 60% |
| both (ours) - plain + podreg | -0.009 | [-0.661, +0.642] | 3 | [-0.1, -0.214, 0.286] | no difference established | -0.009 +- 0.179, first wins 54% |
| both (ours) - plain + hilp | -0.140 | [-0.931, +0.651] | 3 | [-0.115, -0.471, 0.165] | no difference established | -0.140 +- 0.174, first wins 62% |
| both (ours) - plain + t2g (native: head only, pow 1) | -0.026 | [-0.602, +0.550] | 3 | [0.051, -0.287, 0.158] | no difference established | -0.026 +- 0.193, first wins 50% |

Length loss and residual against the plain planner with a head

| contrast (first - second) | mean | 95% paired t | n seeds | per seed | verdict (registered rule) | clip level (48 cells) |
|---|---|---|---|---|---|---|
| length - plain + qrl | -0.065 | [-0.207, +0.078] | 3 | [-0.13, -0.041, -0.023] | no difference established | -0.065 +- 0.145, first wins 62% |
| length - plain + crl | -0.143 | [-0.408, +0.121] | 3 | [-0.251, -0.142, -0.038] | no difference established | -0.143 +- 0.181, first wins 58% |
| length - plain + t2g | -0.123 | [-0.657, +0.411] | 3 | [-0.042, -0.367, 0.039] | no difference established | -0.123 +- 0.205, first wins 52% |
| length - plain + podreg | +0.029 | [-0.395, +0.452] | 3 | [-0.019, -0.112, 0.218] | no difference established | +0.029 +- 0.169, first wins 44% |
| length - plain + hilp | -0.102 | [-0.699, +0.494] | 3 | [-0.035, -0.369, 0.097] | no difference established | -0.102 +- 0.178, first wins 56% |
| residual - plain + qrl | -0.130 | [-0.281, +0.022] | 3 | [-0.181, -0.062, -0.146] | no difference established | -0.130 +- 0.172, first wins 58% |
| residual - plain + crl | -0.209 | [-0.408, -0.009] | 3 | [-0.301, -0.163, -0.161] | first is better | -0.209 +- 0.171, first wins 62% |
| residual - plain + t2g | -0.188 | [-0.619, +0.242] | 3 | [-0.093, -0.388, -0.084] | no difference established | -0.188 +- 0.207, first wins 58% |
| residual - plain + podreg | -0.036 | [-0.330, +0.258] | 3 | [-0.07, -0.134, 0.095] | no difference established | -0.036 +- 0.175, first wins 46% |
| residual - plain + hilp | -0.167 | [-0.653, +0.318] | 3 | [-0.086, -0.391, -0.026] | no difference established | -0.167 +- 0.181, first wins 58% |

podreg as the cost against the other heads as the cost

| contrast (first - second) | mean | 95% paired t | n seeds | per seed | verdict (registered rule) | clip level (48 cells) |
|---|---|---|---|---|---|---|
| plain + podreg - plain + qrl | -0.094 | [-0.485, +0.298] | 3 | [-0.111, 0.072, -0.242] | no difference established | -0.094 +- 0.136, first wins 67% |
| plain + podreg - plain + crl | -0.172 | [-0.481, +0.137] | 3 | [-0.231, -0.029, -0.256] | no difference established | -0.172 +- 0.148, first wins 65% |
| plain + podreg - plain + t2g | -0.152 | [-0.445, +0.142] | 3 | [-0.023, -0.254, -0.179] | no difference established | -0.152 +- 0.154, first wins 60% |
| plain + podreg - plain + hilp | -0.131 | [-0.431, +0.169] | 3 | [-0.015, -0.256, -0.121] | no difference established | -0.131 +- 0.137, first wins 65% |
