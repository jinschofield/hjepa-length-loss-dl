# Scene paths (baseline-matrix agent, bm16). Written 2026-12-17; updated when items appear.

Seed 42 everywhere. HJEPA_HOME = /scratch/js16012/hjepa_home. Code root = /scratch/js16012/H-JEPA_official (assets/eval_trajs resolves to /scratch/js16012/hjepa_home/eval_trajs).

## Two-level models (all four exist; trained Dec 2-4; evaluated as the forced-duration-2 twin "_fd2")

| variant | trained checkpoint | twin used by eval.py (policy=) |
|---|---|---|
| plain (l2o_fixed2) | /scratch/js16012/hjepa_home/ckpts/scene/scene_l2o_fixed2/seed42/scene_l2o_fixed2_object.ckpt | /scratch/js16012/hjepa_home/ckpts/scene/scene_l2o_fixed2_fd2/seed42/scene_l2o_fixed2_fd2_object.ckpt |
| length loss (l2o_rand_uni) | /scratch/js16012/hjepa_home/ckpts/scene/scene_l2o_rand_uni/seed42/scene_l2o_rand_uni_object.ckpt | /scratch/js16012/hjepa_home/ckpts/scene/scene_l2o_rand_uni_fd2/seed42/scene_l2o_rand_uni_fd2_object.ckpt |
| residual (l2o_fact_fixed2_resid) | /scratch/js16012/hjepa_home/ckpts/scene/scene_l2o_fact_fixed2_resid/seed42/scene_l2o_fact_fixed2_resid_object.ckpt | /scratch/js16012/hjepa_home/ckpts/scene/scene_l2o_fact_fixed2_resid_fd2/seed42/scene_l2o_fact_fixed2_resid_fd2_object.ckpt |
| both (l2o_fact_uni_resid) | /scratch/js16012/hjepa_home/ckpts/scene/scene_l2o_fact_uni_resid/seed42/scene_l2o_fact_uni_resid_object.ckpt | /scratch/js16012/hjepa_home/ckpts/scene/scene_l2o_fact_uni_resid_fd2/seed42/scene_l2o_fact_uni_resid_fd2_object.ckpt |
| plain td1 (new Dec 17, --tdist_weight 1.0) | /scratch/js16012/hjepa_home/ckpts/scene/scene_l2o_fixed2_td1/seed42/scene_l2o_fixed2_td1_object.ckpt | /scratch/js16012/hjepa_home/ckpts/scene/scene_l2o_fixed2_td1_fd2/seed42/scene_l2o_fixed2_td1_fd2_object.ckpt |

Epoch snapshots (epoch_1..5) sit beside each trained checkpoint.

## Caches

- Level-1 latents (Dec 2): /scratch/js16012/hjepa_home/l3cache/scene_l1_train.pt, /scratch/js16012/hjepa_home/l3cache/scene_l1_val.pt
- Level-2 latents of the plain model (Dec 17, training split / validation split): /scratch/js16012/hjepa_home/l3cache/llqrl_scene_l2o_fixed2_l2z_train.pt, /scratch/js16012/hjepa_home/l3cache/llqrl_scene_l2o_fixed2_l2z_val.pt (the "llqrl" prefix is only the name the head script expects; all plain-model heads use this cache)
- Level-2 latents of the both model: /scratch/js16012/hjepa_home/l3cache/t2g_scene_l2o_fact_uni_resid_l2z_train.pt, /scratch/js16012/hjepa_home/l3cache/t2g_scene_l2o_fact_uni_resid_l2z_val.pt
- Validation level-2 latents of the plain model used by the flatness check: /scratch/js16012/tmp/bypass/bm16/scene_long/scene_plain_l2z_val.pt

## Distance heads (all trained Dec 17 on the training split only, hindsight-relabelled goals; head.pt inside each directory)

- plain + CRL / QRL / HILP / podreg: /scratch/js16012/hjepa_home/distheads_llqrl/scene_l2o_fixed2/{crl,qrl,hilp,podreg}/head.pt
- plain + T2G: /scratch/js16012/hjepa_home/distheads_t2g/scene_l2o_fixed2/t2g/head.pt (--t2g_clip 16, as Push-T and Cube)
- both + QRL / T2G: /scratch/js16012/hjepa_home/distheads_t2g/scene_l2o_fact_uni_resid/{qrl,t2g}/head.pt
- Planner settings: CRL/QRL/HILP/podreg are added to the model cost (DISTCOST_W=1, DISTCOST_POW=2); T2G replaces it (DISTCOST_ONLY=1, DISTCOST_POW=1). Libraries: see dcell in /scratch/js16012/tmp/bypass/bm16/common.sh.
- Not mine: /scratch/js16012/hjepa_home/distheads_ood17/scene_l2o_fixed2/*_ho (another agent).

## Task files (validation episodes, 50 tasks, generator seed 42)

| goal offset (raw steps) | file | eval config / overrides | step budget | subtasks changed per task (mean) |
|---|---|---|---|---|
| 20 | /scratch/js16012/hjepa_home/eval_trajs/scene/goal_offset_20_val.pt | scene_l2_seg | 30 | 1.10 |
| 80 | /scratch/js16012/hjepa_home/eval_trajs/scene/goal_offset_80_val.pt | scene_l2_seg_o80 | 120 | 1.82 |
| 160 (new) | /scratch/js16012/hjepa_home/eval_trajs/scene/goal_offset_160_val.pt | scene_l2_seg + load_eval_trajs_path=assets/eval_trajs/scene/goal_offset_160_val.pt eval.goal_offset_steps=160 eval.eval_budget=240 | 240 | 2.46 |
| 240 (new) | /scratch/js16012/hjepa_home/eval_trajs/scene/goal_offset_240_val.pt | same with 240 and eval.eval_budget=360 | 360 | 2.92 |

Budget rule: 1.5 x offset. Per-task subtask lists: /scratch/js16012/tmp/bypass/bm16/scene_task_subtasks.json (20, 80) and /scratch/js16012/tmp/bypass/bm16/scene_long/scene_task_subtasks_all.json (160, 240).
Flatness (plain model, level 2): normalised distance reaches 0.63 of the plateau at 160 steps and 0.73 at 240; 0.90 only at about 500 raw steps. File: /scratch/js16012/tmp/bypass/bm16/scene_long/scene_flat_long.json.

## Results directories

/scratch/js16012/hjepa_home/results/<model>_fd2/<tag>/p{42,43,44}/metrics.yaml with tag = scene_l2_seg, scene_l2_seg_o80, scene_l2_seg_o160, scene_l2_seg_o240, plus _dc_<kind> for a head. Live table: /scratch/js16012/tmp/bypass/bm16/MATRIX_status.md.
