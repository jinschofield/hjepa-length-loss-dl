# Section 4: tasks solved

These scripts train the upper level and evaluate the planner. They produce Fig. 2a and the tasks-solved numbers of Section 4.

## Which scripts ran on NYU Torch?

- `pack_train.sbatch` trains the three training seeds of one model as three processes on one GPU. It calls `h_jepa/train_l3.py`.
- `make_twin.sbatch` and `cpu_twin.sbatch` make the evaluation twin (`<name>_fd2`) that holds the length input at 2 (`h_jepa/make_forced_dur.py`).
- `pack_eval_tag.sbatch` and `pack_eval.sbatch` evaluate the three planner seeds of one model as three processes on one GPU. They call `h_jepa/eval.py`.
- `cpu_eval_wp.sbatch`, `cpu_eval.sbatch`, `launch_cpu_eval_wp.sh` and `launch_cpu_eval.sh` evaluate on CPU nodes, with the 50 tasks split into shards.
- `train_cpu.sbatch` trains the upper level on a CPU node.
- `succ_table_dec5.py` prints tasks solved per model and task set.
- `single_level/` trains the single-level variable-length models (appendix, "Single-Level Models").
- `pack_eval_rlb_dec14.sbatch` evaluates the models on the residual lower level (appendix).

## Which kits ran on NYU Cloud Bursting?

- `bursting/ndi/` trains the control without the length input (`--no_dur_input`; appendix, Fig. "Near-Goal Cost and Length-Input Ablation").
- `bursting/ant/` and `bursting/lower/` train and evaluate the single-level LeWM models and the lower levels (one level against two levels; appendix). `bursting/ant/` also runs AntMaze evaluations with the position term and at far goals.
- `bursting/grid/` trains upper levels on lower levels that are trained alone, frozen and end to end (appendix).
- `bursting/hier/` trains the upper levels on the residual lower level (appendix).

## How are the numbers computed?

- Each run folder holds `metrics.yaml` (`success_rate`), `eval_config.yaml` and `planning_compute.json`.
- `report/scripts/make_appendix_figures.py` computes the 95% hierarchical bootstrap intervals.
- `report/scripts/make_slide_figures.py` draws Fig. 2.
