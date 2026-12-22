#!/bin/bash
#SBATCH --account=torch_pr_1492_general
#SBATCH --job-name=sp_smokeB
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:50:00
#SBATCH --output=/scratch/js16012/tmp/bypass/stitchpos/logs/%x_%j.out
# Dec 17: CPU smoke of the new cache / head paths: FourRoom (no xy logging) and our model's AntMaze cache (l2o_fact_uni_resid).
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=
P=/scratch/js16012/envs/hjepa/bin/python; H=$HJEPA_HOME; D=/scratch/js16012/tmp/bypass/stitchpos; SM=$D/smoke; cd $D; rc=0
run() { local tag=$1 TR=$2 VA=$3; shift 3
  env "$@" $P mine_pairs.py --space l2 --cache $TR --out $SM/pairs_$tag.pt --max_episodes 300 --device cpu --dchunk 6000 2>&1 | grep -E "MINED|rror|Trace|Killed" | cut -c1-900
  for l in exp; do for pa in "--pairs $SM/pairs_$tag.pt --thr q50" ""; do o=$SM/${tag}_${l}_$([ -n "$pa" ] && echo st || echo within)/head.pt
    $P train_stitch.py --cache $TR --val_cache $VA --out $o --loss $l $pa --variant smoke_$tag --smoke --device cpu 2>&1 | grep -E "^(HEAD|VAL|SAVED)|rror|Trace|Killed" | cut -c1-330
    $P -c "
import importlib.util as u, torch
sp = u.spec_from_file_location('_distheads', '/scratch/js16012/baselines/distance/heads.py'); m = u.module_from_spec(sp); sp.loader.exec_module(m)
h, ck = m.load_head('$o', kind=None); x = torch.randn(2, 5, ck['din'], requires_grad=True); g = torch.randn(2, 1, ck['din'])
d = h.distance(x, g.expand_as(x)) ** 2; d.sum().backward(); print('HOOKOK', '$tag', ck['din'], ck['enc_hash'], float(x.grad.abs().sum()) > 0)" 2>&1 | grep -v -i warn | tail -1; [ -f $o ] || rc=1; done; done; }
run fr $H/l3cache/dist_fourroom_s42_l2z_train.pt $H/l3cache/dist_fourroom_s42_l2z_val.pt NOXY=1
run both $H/l3cache/t2g_l2o_fact_uni_resid_l2z_train.pt $H/l3cache/t2g_l2o_fact_uni_resid_l2z_val.pt X=1
$P -c "import json; print('QRL-on-both head enc_hash', json.load(open('$H/distheads_t2g/l2o_fact_uni_resid/qrl/head.pt.json'))['enc_hash'])"
echo "rc=$rc"; exit $rc
