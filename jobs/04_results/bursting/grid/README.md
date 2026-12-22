# Grid kit (Dec 11): top level x bottom level x {frozen, end-to-end}, Cloud Bursting

Status: prepared, NOT submitted. Nothing in this kit has run. No file in `H-JEPA_official` (Torch or Bursting) was changed;
the four new configs are installed on Bursting by `grid_install.sh` (copy, never overwrite).

Bundle: `burst_grid.tar.gz` (unpacks to `/scratch/js16012/burst_grid`). Steps for the author: `PASTE.txt`.


## 0. Update Dec 11 (user decision): ONE end-to-end cell

- Cell: FourRoom, length top (`l2o_rand_uni` recipe: random lengths 1-3, uniform histogram, length loss 0.1), plain bottom.
  Trained jointly: `fourroom_e2e_rand_uni_bplain`. Its frozen twin is `fourroom_l2o_rand_uni_lw` (batch 1).
- No equivalent exists on Torch. The only joint FourRoom runs there are `fourroom_hjepa_l2` (the authors' model, unsegmented) and
  `fourroom_seg_fixed2_nd` (fixed stride). AntMaze's `seg_rand_uni` is the same recipe in the other environment.
- `grid_chain.sh` has a new selector, `E2E_CELLS` (default `rand_uni:plain`; `all` = the whole end-to-end grid). With
  `PARTS=e2e` the chain submits 2 jobs, both on DL and both behind the smoke gate:
  1. `gx_fourroom_rand_uni_plain`: training, one GPU, about 9.5 GPU-h.
  2. `ge_fourroom_rand_uni_plain_x_fourroom_l2_seg`: planner seeds 42 43 44 packed on one GPU, afterok, about 2.5 GPU-h.
- Total: about 12 DL GPU-h.
- Packing: a single joint pixel training fills the GPU on its own (ViT encoder, batch 128), so it is not packed with other processes.
  The evaluation is packed.
- The rest of section 3-5 (FourRoom e2e = 24 jobs) applies only with `E2E_CELLS=all`.

## 1. The grid

- TOP (level 2): the four l2o recipes. plain = `l2o_fixed2`, residual = `l2o_fact_fixed2_resid`, length = `l2o_rand_uni`,
  both = `l2o_fact_uni_resid`.
- BOTTOM (level 1, single-level models, seed 42):
  - plain = `<env>_lewm`
  - residual = `<env>_lewm_resid`
  - length = variable-length level-1 blocks + duration loss, histogram 5/10/15 env steps at 0.8/0.15/0.05: AntMaze `lewm_seg1_rf`
    (exists on Torch, 7 epochs, flat planner 28/34/38), FourRoom `fourroom_lewm_seg1_rf` (NEW config, trained by this kit).
- MODE: frozen = `train_l3.py` on the frozen bottom (as the l2o runs); e2e = `main_hjepa.py`, both levels trained jointly.
- Training seed 42 only. Evaluation: normal goals, planner seeds 42 43 44 (`FAR=1` adds far goals).

## 2. Answers to the three questions

### (1) FourRoom length config

Not available before. New: `configs/fourroom_lewm_seg1_rf.yaml` (the grid uses this one) and `configs/fourroom_lewm_seg1.yaml`
(3-7 steps, for completeness). They are written by analogy with `ant_lewm_seg1(_rf)`.

- FourRoom's block is 5: `data.dataset.level1.frameskip = 5` and `fourroom_flat action_block = 5`.
- The action is 2-d, so the pooled block latent is 10-d. This is the same as `pusht_lewm_seg1`.
- The rest comes from `fourroom_lewm`: 10 epochs, batch 128, SIGReg 0.72.
- FourRoom episodes have 401 steps, so 15-step blocks fit.
- Hydra composition of all four new configs was checked on Torch (hydra and omegaconf only, no torch).

### (2) `train_l3.py` on a frozen length (seg1) bottom

Static reading says it works with no code change. This path has never run (no top level exists on any seg1 bottom), so the smoke job
tests it first.

- `l3_cache.py --level 1`. For a one-level model, `jepa2` is None (`l3_cache.py` line 38). `jepa1.encode` takes the segmented branch
  (`models/jepa.py` 554-562). `action_conditioning` reshapes the flat (T, 5·a) block to (T, 5, a) with `seg_len = 5`. The cached
  `action_0` = `action_embed(pooled) + dur_embed(5/15)` has the width `embed_dim`, the same as a plain bottom's `action_0`. So
  `level2.action_encoder.input_dim = level1.wm.embed_dim` still holds.
- `train_l3.py` line 543 keeps the bottom's own level-1 module when it has `seg_d_max` (the seg1 level does), instead of
  `load_state_dict` into a plain level 1.
- At planning time, a segmented level 1 uses the planner's 5-step block as its length (`jepa.py` 646-647). It ignores `force_dur`,
  so no level-1 twin is needed. The `_fd5` twins on Torch are no-ops.
- Changes needed: none found. The risks are runtime only, and the smoke job covers each one: cache shapes, train_l3 on the seg1 level,
  and the planner.

### (3) End-to-end options through overrides

All four tops work with overrides on `<env>_hjepa_l2_seg`. The plain and residual bottoms also work with overrides. The length bottom
needs a level-1 block, so it uses a new base config, `<env>_hjepa_l2_seg_l1rf` (a config file, not a code change). All strings were
composed with Hydra on Torch.

| option | override / config |
|---|---|
| top plain | `level2.segmentation.mode=fixed level2.segmentation.stride=2 level2.segmentation.d_min=2 level2.segmentation.d_max=2` |
| top length | `level2.segmentation.mode=random level2.segmentation.d_min=1 level2.segmentation.d_max=3 level2.segmentation.hist.1=0.34 level2.segmentation.hist.2=0.33 level2.segmentation.hist.3=0.33` |
| top residual | the top-plain overrides + `+level2.factored.mode=resid +level2.factored.lam=0` |
| top both | the top-length overrides + `+level2.factored.mode=resid +level2.factored.lam=0` |
| bottom plain | (none), base `<env>_hjepa_l2_seg` |
| bottom residual | `+level1.factored.mode=resid +level1.factored.lam=0` |
| bottom length | base `<env>_hjepa_l2_seg_l1rf` (new config) |
| always | `--config-name <base> output_model_name=<env>_e2e_<arm>_b<bottom> seed=42 planning_eval.enabled=false final_probing_decoding_eval.enabled=false` |

Example (FourRoom, both / length):

```
python main_hjepa.py --config-name fourroom_hjepa_l2_seg_l1rf output_model_name=fourroom_e2e_fact_uni_resid_blen seed=42 planning_eval.enabled=false final_probing_decoding_eval.enabled=false level2.segmentation.mode=random level2.segmentation.d_min=1 level2.segmentation.d_max=3 level2.segmentation.hist.1=0.34 level2.segmentation.hist.2=0.33 level2.segmentation.hist.3=0.33 +level2.factored.mode=resid +level2.factored.lam=0
```

The chain prints the exact string for every cell.

TRAP, found and avoided: `level2.segmentation.hist={1:0.34,2:0.33,3:0.33}` merges the int keys next to the config's string keys. The
result is `{'1':0.25,'2':0.5,'3':0.25,1:0.34,2:0.33,3:0.33}`, so random lengths are drawn from six entries without any error. This is
the silent config-drop class again. Use the per-key form above.

Cells that need code changes: none found. Two paths have never run, and the smoke job tests both:

- The residual level 2 in the JOINT trainer. `hjepa_utils.py` 389-393 sets `factored_on_embed`. With `mode=resid`, Δ is unused, and
  training (`_fac`) and planning (`jepa.py` 692/709) both give state + ε. This is the same function as train_l3's resid tops.
- The seg1 + segmented level-2 joint path with the receptive-field blocks. Only the short-hist `seg12_rand_short` has run.

## 3. Cells (seed 42)

GPU-h = A100 estimate. It is the Torch elapsed time with about 1.3x margin. Sources:

- top training: epoch timestamps of the l2o arms, 1.0-2.3 h per arm alone (AntMaze), 0.9-1.5 h (FourRoom)
- evaluation: `rc=0 elapsed` per planner seed, 1.8 h (AntMaze), 1.3-1.5 h (FourRoom)
- lower level: `fourroom_lewm_resid` 0.5 h/epoch; `lewm_seg1_rf` 3.5 h/epoch
- AntMaze e2e: about 3 h/epoch (plain) to about 7 h/epoch (segmented, 2.7 it/s)

Packing (3 evaluations or up to 4 trainings per GPU) is assumed to cost about 1.6x one process. This is not measured on Bursting.
Calibrate it from the first `hier` wave-2/3 logs.

Per-job estimates:

| job | FourRoom | AntMaze |
|---|---|---|
| cache | 0.2 | 0.5 |
| top training, 1 arm | 2 | 3 |
| top training, 2-3 arms | 3 | 4 |
| top training, 4 arms | 3.5 | 5 |
| evaluation (3 planner seeds packed), normal goals | 2.5 | 3.5 |
| evaluation, far goals | 3.5 | 5 |
| e2e training | 9.5 | 40 |
| length lower level (10 epochs + flat planner) | 8 | exists |

Account rule (yours):

- any length option → DL `ds_ga_1008_002-2026fa`
- else any residual option → CV `csci_ga_2271-2026fa`
- plain/plain (the shared baseline) → DL

Status keys:

- EXIST = on Torch (results stay there, nothing re-run)
- HIER = hier kit wave 2/3 (`<env>_rlb_<arm>`; queued only after wave 1, DL account per the hier kit, 3 seeds)
- NEW = this kit
- DEFER = in the kit, off by default

### Frozen

| env | top | bottom | status | name | acct | GPU-h (train share + eval) |
|---|---|---|---|---|---|---|
| FourRoom | plain | plain | NEW | fourroom_l2o_fixed2_lw | DL | 1 + 2.5 |
| FourRoom | residual | plain | NEW | fourroom_l2o_fact_fixed2_resid_lw | CV | 2 + 2.5 |
| FourRoom | length | plain | NEW | fourroom_l2o_rand_uni_lw | DL | 1 + 2.5 |
| FourRoom | both | plain | NEW | fourroom_l2o_fact_uni_resid_lw | DL | 1 + 2.5 |
| FourRoom | all 4 | residual | HIER | fourroom_rlb_l2o_* | (DL, hier) | not counted here |
| FourRoom | all 4 | length | NEW | fourroom_l2o_*_ls | DL | 0.9 + 2.5 each |
| AntMaze | plain | plain | EXIST | l2o_fixed2_lw (ant_l2_seg 42/48/36; seeds 42-44) | – | 0 |
| AntMaze | residual | plain | NEW | l2o_fact_fixed2_resid_lw | CV | 3 + 3.5 |
| AntMaze | length | plain | NEW | l2o_rand_uni_lw | DL | 2 + 3.5 |
| AntMaze | both | plain | NEW | l2o_fact_uni_resid_lw | DL | 2 + 3.5 |
| AntMaze | all 4 | residual | HIER | ant_rlb_l2o_* | (DL, hier) | not counted here |
| AntMaze | all 4 | length | NEW | l2o_*_ls | DL | 1.25 + 3.5 each |

Bottom and cache jobs (all DL):

- `fourroom_lewm_seg1_rf`: 8
- caches: FourRoom plain/len 0.2 each; AntMaze plain/len 0.5 each

Command per frozen cell:

```
train_l3.py --name <name> --seed 42 --level 2 --config <env>_hjepa_l2_seg --pretrained <bottom object> --cache <grid cache>_train.pt --val_cache <grid cache>_val.pt --out_root $H/ckpts/<env> <armspec> --log_every 2000
```

- `armspec` is from `hier_common.sh`.
- Then the `_fd2` twin, `verify_grid.py` (level-1 hash equal to the bottom; kinds of both levels), and `eval.py --config-name <env>_l2_seg`.

### End-to-end (`grid_e2e.sbatch`, then `grid_eval.sbatch`)

| env | top | bottom | status | acct | GPU-h |
|---|---|---|---|---|---|
| FourRoom | plain | plain | NEW | DL | 12 |
| FourRoom | residual | plain | NEW | CV | 12 |
| FourRoom | length, both | plain | NEW | DL | 12 each |
| FourRoom | plain, residual | residual | NEW | CV | 12 each |
| FourRoom | length, both | residual | NEW | DL | 12 each |
| FourRoom | all 4 | length | NEW | DL | 12 each |
| AntMaze | plain | plain | EXIST (near match): seg_fixed2, fixed stride 2, head trained on d 1..3 with all-2 targets; ant_l2_seg 32/32/42 | – | 0 |
| AntMaze | length | plain | EXIST: seg_rand_uni (exact recipe), seg_rand_uni_fd2 40/38/36 | – | 0 |
| AntMaze | other 10 | – | DEFER (`XENVS="fourroom ant"`) | CV 3, DL 7 | 43.5 each |

Note: Torch `seg12_rand_short` is a seg1 (3-7, short histogram) bottom with a short-histogram length top, trained end-to-end (26/24/34
on ant_l2_seg). It is related to the AntMaze length/length cell but is NOT the grid's length/length cell (the histograms differ).

## 4. Totals (seed 42, normal goals)

| part | jobs (CV / DL) | GPU-h CV | GPU-h DL |
|---|---|---|---|
| smoke | 0 / 1 | 0 | 1 |
| frozen FourRoom (bottom, 2 caches, 3 trainings, 8 evaluations) | 2 / 12 | 4.5 | 32.4 |
| frozen AntMaze (2 caches, 3 trainings, 7 evaluations) | 2 / 10 | 6.5 | 31 |
| **batch 1 = smoke + frozen** | **4 / 23** | **11** | **64** |
| e2e FourRoom (12 trainings + 12 evaluations) | 6 / 18 | 36 | 108 |
| e2e AntMaze (deferred; 10 + 10) | 6 / 14 | 130 | 305 |
| far goals, frozen (optional, FAR=1) | 2 / 13 | 8.5 | 54.5 |
| whole grid without AntMaze e2e and far goals | 10 / 41 | 47 | 172 |

## 5. Budget and recommendation

- CV: about 66 GPU-h free after wave 1. ID-WM needs 12-26, so 40-54 GPU-h are usable.
- DL: about 205 GPU-h free after wave 1.
- WARNING: the hier kit's own wave 2/3 is also on DL. It is not yet in the queue and is not in the 205 figure. With the per-job numbers
  above, waves 2/3 for four environments x three seeds with far goals come to about 270 DL GPU-h. That alone is more than DL has.
  The seed-42, normal-goal part for FourRoom + AntMaze (the residual-bottom row of this grid) is about 33.
- Recommended first batch (fits):
  1. smoke (1 job, about 1 DL GPU-h)
  2. after the smoke passes: `PARTS="bottom frozen"`, FourRoom + AntMaze. 26 jobs: CV about 11, DL about 63.
  3. Decide the hier wave 2/3 scope (for example seed 42 + normal goals first) before more DL spending.
- FourRoom e2e (24 jobs; CV 36, DL 108) is batch 2, after the frozen results. The CV part fits only if ID-WM uses 18 GPU-h or less.
  Otherwise run only the e2e residual/residual cell first (`TOPS=l2o_fact_fixed2_resid XBOTTOMS=resid`, 12 CV GPU-h).
- AntMaze e2e: about 43.5 GPU-h per cell, 435 for the 10 cells. It does not fit either account. Run only if FourRoom e2e shows an
  interaction worth it.

## 6. Risks and open points

- Plain bottom: the main results (4 tops, seeds 42-44) sit on the AUTHORS' level 1 of `<env>_hjepa_l2`, which was co-trained with a
  level 2. They do not sit on `<env>_lewm`. The grid's matched plain row is `<env>_lewm` (single-level, like the residual and length
  bottoms). Only AntMaze `l2o_fixed2_lw` existed. The main results remain a reference row. Set `BOTTOMS=len` to skip the new
  plain-row cells (CV 11 → 0, DL about 25 less) if you accept that mismatch.
- `ant_lewm` on Torch has no config.yaml. It has been there since Oct 7, probably the released checkpoint, so its recipe against
  `ant_lewm_resid` / `lewm_seg1_rf` (7 epochs each) is not verified. FourRoom's `fourroom_lewm` was trained on Bursting on Dec 8
  (burst_lower), with the same recipe as `fourroom_lewm_resid`.
- e2e batch 128 on the 40 GB A100 is unmeasured. A segmented item holds up to 13 frames per sample. The smoke job prints peak GPU memory
  after 20 batches. If a cell runs out of memory, set `BATCH=64`. This is a recipe change against the Torch e2e runs, so log it.
- AntMaze e2e (about 40 h) exceeds the 16 h job limit. A re-run of the chain resubmits after TIMEOUT, and training resumes from
  `lightning_resume`.
- Bursting nodes shut down after 20 minutes of low GPU use. Training checkpoints every 2000 steps (main_hjepa) and every 5000 steps
  (train_l3), and jobs requeue after NODE_FAIL.
- In a dry run, a job that depends on a job "submitted" in the same dry run shows `--dependency=afterok:<the-job-above>`. A real run
  fills in the id.
- The chain submits at most `MAXSUB=40` jobs per run (queue-size rule). The full batch 1 is 26.

## 7. Files

```
burst_grid/
  configs/  fourroom_lewm_seg1(_rf).yaml, ant_hjepa_l2_seg_l1rf.yaml, fourroom_hjepa_l2_seg_l1rf.yaml
  ckpts/    ant/ant_lewm/seed42, ant/lewm_seg1_rf/seed42 (Torch copies; MD5 checked by grid_install.sh)
  jobs/     grid_chain.sh (DRY=1), grid_status.sh, grid_install.sh, grid_common.sh, verify_grid.py,
            grid_{smoke,bottom,cache,train,e2e,eval}.sbatch + grid_body_*.sh
```

It sources the hier kit (`/scratch/js16012/burst_hier/jobs/hier_common.sh`) and burst_lower's `common.sh`, which already exist on
Bursting.

Checks done on Torch:

- `bash -n` on every script
- `py_compile` of verify_grid.py
- Hydra composition of the configs and override strings
- the chain in `DRY=1` with stubbed sbatch/squeue on a fake Bursting state: smoke gate, 40-job cap, account split, EXISTING skips,
  dependencies
