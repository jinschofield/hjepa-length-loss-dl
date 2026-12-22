# Dec 11 (grid kit). Sourced by every job and script of the top x bottom x {frozen, end-to-end} grid on Cloud Bursting.
# Grid (training seed 42 first; FourRoom and AntMaze):
#   TOP    = the four level-2 recipes of the l2o arms: l2o_fixed2 (plain), l2o_fact_fixed2_resid (residual), l2o_rand_uni (length loss),
#            l2o_fact_uni_resid (both)                                                      [ARMS and armspec of hier_common.sh]
#   BOTTOM = plain (<env>_lewm), resid (<env>_lewm_resid), len (variable-length level-1 blocks + duration loss: AntMaze lewm_seg1_rf,
#            FourRoom fourroom_lewm_seg1_rf, both with the 5/10/15 receptive-field histogram)
#   MODE   = frozen (train_l3.py on the frozen lower level, as the l2o runs) | e2e (main_hjepa.py, both levels trained jointly)
# The frozen residual-bottom row is the hier kit's wave 2 (names <env>_rlb_<arm>); this kit only reports it.
# Reuses hier_common.sh (which reuses burst_lower's common.sh): S H R L P stage envrow envrow2 hrow evalrow nevals gl_pick ARMS armspec.
source ${HIER_COMMON:-/scratch/js16012/burst_hier/jobs/hier_common.sh} || return 1
KG=${KG:-$S/burst_grid}; JG=$KG/jobs
ACV=${ACV:-csci_ga_2271-2026fa}; ADL=${ADL:-ds_ga_1008_002-2026fa}
BOTS="plain resid len"

pfx() { [ "$1" = ant ] || echo "${1}_"; }
# The frozen lower level of each bottom (seed 42).
lowername() { case $2 in plain) echo "${1}_lewm";; resid) echo "${1}_lewm_resid";; len) [ "$1" = ant ] && echo lewm_seg1_rf || echo "${1}_lewm_seg1_rf";; esac; }
lowerobj() { local n; n=$(lowername $1 $2); echo "$H/ckpts/$1/$n/seed42/${n}_object.ckpt"; }      # ENVDIR = env name for ant and fourroom
lowerdone() { local n; n=$(lowername $1 $2); [ -f $H/ckpts/$1/$n/seed42/DONE ] && [ -f $(lowerobj $1 $2) ]; }
# What level 2 must be, per arm (verify_grid.py kinds).
topkind() { case $1 in l2o_fixed2) echo fixed2;; l2o_fact_fixed2_resid) echo fixed2_resid;; l2o_rand_uni) echo uni;; l2o_fact_uni_resid) echo uni_resid;; esac; }
# Frozen cell names. plain: <pfx><arm>_lw (the name of AntMaze's existing l2o_fixed2_lw on ant_lewm); len: <pfx><arm>_ls; resid: hier kit's rlb name.
fname() { case $3 in plain) echo "$(pfx $1)${2}_lw";; len) echo "$(pfx $1)${2}_ls";; resid) echo "${1}_rlb_${2}";; esac; }
# End-to-end cell names, base config and overrides.
xname() { echo "${1}_e2e_${2#l2o_}_b${3}"; }
xconfig() { [ "$3" = len ] && echo "${1}_hjepa_l2_seg_l1rf" || echo "${1}_hjepa_l2_seg"; }
TOPF="level2.segmentation.mode=fixed level2.segmentation.stride=2 level2.segmentation.d_min=2 level2.segmentation.d_max=2"
TOPU="level2.segmentation.mode=random level2.segmentation.d_min=1 level2.segmentation.d_max=3 level2.segmentation.hist.1=0.34 level2.segmentation.hist.2=0.33 level2.segmentation.hist.3=0.33"
RES2="+level2.factored.mode=resid +level2.factored.lam=0"; RES1="+level1.factored.mode=resid +level1.factored.lam=0"
# NOTE: never write the histogram as level2.segmentation.hist={1:0.34,...}: Hydra merges int keys next to the config's string keys
# ({'1': 0.25, '2': 0.5, '3': 0.25, 1: 0.34, ...}, checked Dec 11) and random_lengths then draws from six entries. Per-key overrides are exact.
xoverrides() {   # env arm bottom
  local o; case $2 in l2o_fixed2|l2o_fact_fixed2_resid) o="$TOPF";; *) o="$TOPU";; esac
  case $2 in *_resid) o="$o $RES2";; esac; [ "$3" = resid ] && o="$o $RES1"; echo "$o"; }
xargs_() { echo "--config-name $(xconfig $1 $2 $3) output_model_name=$(xname $1 $2 $3) seed=42 planning_eval.enabled=false final_probing_decoding_eval.enabled=false $(xoverrides $1 $2 $3)"; }

# Account rule (the user's): any length option -> DL; else any residual option -> CV; plain/plain (the shared baseline) -> DL.
acct_of() {   # arm bottom
  case $1 in l2o_rand_uni|l2o_fact_uni_resid) echo $ADL; return;; esac; [ "$2" = len ] && { echo $ADL; return; }
  case $1 in l2o_fact_fixed2_resid) echo $ACV; return;; esac; [ "$2" = resid ] && { echo $ACV; return; }; echo $ADL; }
ashort() { [ "$1" = "$ACV" ] && echo cv || echo dl; }

# Cells that already exist on Torch (seed 42; results stay there, nothing is re-run). Prints the note, returns 0 if the cell exists.
existing() {   # mode env arm bottom
  case "$1 $2 $3 $4" in
    "frozen ant l2o_fixed2 plain")  echo "Torch l2o_fixed2_lw (ant_lewm bottom; seeds 42-44; ant_l2_seg 42/48/36 at ts42)";;
    "e2e ant l2o_fixed2 plain")     echo "Torch seg_fixed2 (near match: fixed stride 2, head trained on d 1..3 with all-2 targets; ant_l2_seg 32/32/42)";;
    "e2e ant l2o_rand_uni plain")   echo "Torch seg_rand_uni (exact recipe; seg_rand_uni_fd2 ant_l2_seg 40/38/36)";;
    *) return 1;; esac; }

# Evaluations per environment: hier_common's hrow EVALS (1 = normal goals; 2 = far goals for fourroom/ant). FAR=1 adds the far goals.
evis() { [ -n "${FAR:-}" ] && echo "1 2" || echo "1"; }
results_n() { local n=0 s; for s in 42 43 44; do [ -f $H/results/$1/$2/p$s/metrics.yaml ] && n=$((n+1)); done; echo $n; }   # twin tag
results_s() { local s; for s in 42 43 44; do grep -h ^success_rate $H/results/$1/$2/p$s/metrics.yaml 2>/dev/null | awk '{printf "%.0f ",$2}'; done; }
cachep() { echo "$H/l3cache/grid_${1}_${2}_s42_l1"; }     # env bottom -> prefix of _train.pt / _val.pt
