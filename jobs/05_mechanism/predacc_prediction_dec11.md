# Does the length-loss predictor predict real segments better on large / long macro-actions?  Filed Dec 10 (before any run).
Script `predacc_dec11.py` (CPU sbatch `predacc.sbatch`, one job per env, nothing trained). Output `predacc_dec11.json` (per-env parts `predacc_dec11_<env>.json`).
Question (co-adaptation account): the plain model + the length-loss (LL) stored set lost 24 points in FourRoom, so the LL gain may need the LL
predictor itself, i.e. LL dynamics learned to predict the large moves its wider stored set proposes.
Models: plain = `<pre>l2o_fixed2`, LL = `<pre>l2o_rand_uni`, training seeds 42/43/44; checkpoint seed42.
Data: validation level-1 caches (Push-T: training split, as in forward_share_truth_dec10.py), up to 30k segment starts sampled with rng seed 0,
restricted to starts with 4 more blocks in the episode, the SAME items for every model.
Per model, in its own latent space, each segment encoded with its own encoder, action encoder and duration embedding:
- (a) length L in {1,2,3}: rel = ||P(h0, c_L) - h_L|| / ||h_L - h0||, median over items (items with ||h_L - h0|| below 1e-6 dropped).
- (b) the same within quintiles of the model's own macro-action norm ||z|| (per length).
- (c) length 4: two chained length-2 steps (second step from the first prediction) vs the real end at 4 blocks; plus a direct length-4
  step if the model's d_max >= 4. Lengths above a model's d_max cannot be encoded and are reported as missing.
- Plain was trained on length 2 only: its lengths 1, 3 (and 4) are OUT OF TRAINING; its chained 2+2 uses only trained lengths.
Prediction (co-adaptation account): LL relative error < plain on the large / long macro-actions (length 3, top ||z|| quintile, chained 4)
in FourRoom (and Cube), and NOT in Push-T / AntMaze.
Verdict rule (median rel. error, mean over 3 seeds; "lower" = LL below plain by >= 10% of plain and in >= 2 of 3 seeds paired):
- SUPPORTED if, at length 2 top ||z|| quintile AND at chained 4, LL is lower in FourRoom, and NOT lower in Push-T and AntMaze (Cube free).
- REFUTED if LL is lower in Push-T/AntMaze as much as in FourRoom (no env selectivity) or not lower in FourRoom.
- Length 2 is the fair comparison (both trained on it); length 1/3 are reported but plain's are out-of-training and cannot decide the verdict.

## Result (Dec 10 22:25 ET, appended after the run; table `predacc_table.py`, merged `predacc_dec11.json`)
Plain d_max = 2 (length 3/4 cannot be encoded); LL d_max = 3 (no direct length 4). Length 2 median rel. error, plain vs LL (mean over 3 seeds):
FourRoom 0.108 vs 0.175, Cube 0.129 vs 0.283, Push-T 0.161 vs 0.336, AntMaze 0.287 vs 0.386. Top ||z|| quintile and chained 2+2: LL higher in every env.
LL lower than plain by >= 10% in 0/3 seeds for every env and measure (one AntMaze chain-q5 seed the exception).
VERDICT: REFUTED. LL's predictor is not more accurate on large/long real moves in FourRoom (it is ~2x worse); no env selectivity.
