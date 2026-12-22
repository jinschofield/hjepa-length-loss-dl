# Length loss and subgoal reachability: prediction (filed Dec 10, before results)

Hypothesis (user, Nov 29 "realistic waypoints"): the length loss makes the level-2 subgoals more reachable by level 1.

Prediction: rand_uni reaches more subgoals than fixed2 in AntMaze and Cube (where it helps) and not in Push-T.
FourRoom (helps at normal goals in the wp runs, 66/72/60 vs 100/86/88) is reported but not part of the pass rule.

Measure: p_reached_q, the exact rule of /scratch/js16012/tmp/bypass/hijack/reach_q.py and
/scratch/js16012/tmp/reach/p1_3_reachability_valid.json. Per top-level planning call with a first imagined waypoint w1:
ratio = mean sq. dist(next call's real level-2 latent, w1) / mean sq. dist(w1, this call's real level-2 latent);
reached if ratio < 0.25. Calls without a next call in the same task are dropped.

Models: {env}_l2o_fixed2{,_ts43,_ts44}_fd2 vs {env}_l2o_rand_uni{,_ts43,_ts44}_fd2, planner seed 42, 50 tasks, CPU.
Logs: Cube, Push-T, FourRoom from results/<arm>/wp/p42/wplog (Dec 5, plain planner, HJEPA_WPLOG).
AntMaze: plain seed 42 from tmp/bypass/hijack/runs/l2o_fixed2_fd2 (read-only hooks); the other five models run now,
one process per task (OSMesa multi-chunk bug), runs in tmp/bypass/lenreach/runs.

Statistic: per task, the share of reached calls; difference rand_uni - fixed2 paired by (training seed, task);
95% CI from a bootstrap over tasks (10k resamples, the 3 seeds of a task resampled together).

Pass, per env: CI of the difference above 0 in AntMaze and in Cube, and the CI in Push-T includes 0 or is below 0.
Fail: either AntMaze or Cube CI includes 0 or is below 0, or Push-T CI is above 0 by as much as the smaller of AntMaze/Cube.

Confound check (timidity): waypoint step size = sqrt(D * mean sq. dist(w1, o)) / step_true, where step_true is the
median norm of a real length-2 level-2 step on validation windows for the same model (results/diag/lenmech_<env>_*.json).
If rand_uni reaches more only with smaller steps, the gain is timidity, not realism. Also reported: reached share in
waypoint-size bins pooled over both arms.

Note before results: the seed-42 GPU ambition logs (p1_3_reachability_existing_logs.json) already show rand_uni at or below
fixed2 (AntMaze 0.277 vs 0.313, Cube 0.64 vs 0.72, Push-T 0.454 vs 0.569, FourRoom 0.924 vs 0.924). I expect this test
to fail; it is filed as the author's hypothesis.

## Result (Dec 10/11, lenreach/lenreach_result.json; script lenreach/lenreach_analyse.py)
Reached share fixed2 -> rand_uni, diff [95% CI], first-waypoint size (x real length-2 step):
- AntMaze 0.309 -> 0.296, -0.013 [-0.041, 0.016]; size 0.56 -> 0.90 (+0.34 [0.31, 0.37])
- Cube    0.627 -> 0.627,  0.000 [-0.10, 0.10] (1 top-level call per task); size 0.68 -> 0.61 (-0.07 [-0.12, -0.03])
- Push-T  0.572 -> 0.448, -0.125 [-0.179, -0.068]; size 0.75 -> 0.75
- FourRoom 0.907 -> 0.922, +0.015 [-0.004, 0.033]; size 1.17 -> 1.33 (+0.19 [0.15, 0.22])
Size-matched (pooled quartiles): rand_uni reaches less or equal in every AntMaze and Push-T bin, equal in FourRoom, mixed in Cube.
Device check: plain seed-42 CPU logs match the GPU reference (AntMaze 0.30 vs 0.31, Push-T 0.58 vs 0.57, Cube 0.68 vs 0.72).
Verdict: FAIL. The length loss does not make subgoals more reachable where it helps; it makes them bigger (AntMaze, FourRoom) at equal reach rate.
