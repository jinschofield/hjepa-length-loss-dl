# Dec 16: steps of the bm16 jobs (STEP=...). Sourced by job_gpu.sbatch / job_cpu.sbatch after common.sh.
SM=${SMOKE:+_smoke}; DEVA=""; [ -n "${DEV:-}" ] && DEVA="--device $DEV"; [ -n "${SMOKE:-}" ] && export HR=$D/smoke
zc() { echo $H/l3cache/${2:-llqrl}_${1}_l2z${SM}_$3.pt; }   # MODEL PREFIX SPLIT
kinds_of() { case $1 in scene) echo "crl qrl hilp podreg t2g both:qrl both:t2g";; *) echo "crl hilp podreg";; esac; }
step_heads() {  # UNIT = pusht | cube | scene. Heads on the frozen level-2 latents of the TRAINING split (l3cache/<env>_l1_train.pt); the validation split only scores.
  local e=${UNIT:?} pids="" rc=0 spec m k code x zp out l1 sp
  ( cd $SNAP && CUDA_VISIBLE_DEVICES= $P tests/test_heads.py 2>&1 | tail -2 ); ( cd $POD && CUDA_VISIBLE_DEVICES= $P tests/test_pod.py 2>&1 | tail -2 )
  for m in ${e}_l2o_fixed2 $([ $e = scene ] && echo ${e}_l2o_fact_uni_resid); do zp=llqrl; case $m in *fact_uni_resid) zp=t2g;; esac
    for sp in train val; do out=$(zc $m $zp $sp); l1=$H/l3cache/${e}_l1_$sp.pt; [ -f $out ] && { echo "cache present: $out"; continue; }
      ( cd $SNAP && $P build_cache.py --model $H/ckpts/$e/$m/seed42/${m}_object.ckpt --twin $H/ckpts/$e/${m}_fd2/seed42/${m}_fd2_object.ckpt --l1 $l1 --out $out ${SMOKE:+--max_episodes 30} $DEVA 2>&1 | grep -E "ENC|saved|rror|Trace|Killed" | cut -c1-300 )
      [ -f $out ] || { echo "BLOCKED: cache $out not written"; return 4; }; done; done
  echo "caches done at ${SECONDS}s"
  ( while sleep 600; do nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader 2>/dev/null | sed 's/^/[gpu] /'; done ) & mon=$!
  for spec in $(kinds_of $e); do m=${e}_l2o_fixed2; k=$spec; zp=llqrl; case $spec in both:*) m=${e}_l2o_fact_uni_resid; k=${spec#both:}; zp=t2g;; esac
    dcell $m $k || return 9; [ -f $HEAD ] && { echo "done: $m $k"; continue; }; mkdir -p $(dirname $HEAD); code=$(dirname $LIB); x="--max_minutes ${HEAD_MAX_MIN:-400}"
    [ $code = $T2G ] && x="--t2g_clip 16 $x"
    ( cd $code; OMP_NUM_THREADS=2 $P train_heads.py --kind $k --cache $(zc $m $zp train) --val_cache $(zc $m $zp val) --out $HEAD $x $DEVA ${SMOKE:+--smoke} > $(dirname $HEAD)/train.log 2>&1; r=$?
      grep -E "^(HEAD|VAL|SAVED)|time cap|rror|Trace" $(dirname $HEAD)/train.log | sed "s/^/[$m $k] /" | cut -c1-600; exit $r ) & pids="$pids $!"
    [ -n "${SMOKE:-}" ] && { wait $!; }
  done
  for p in $pids; do wait $p || rc=1; done; kill $mon 2>/dev/null
  for spec in $(kinds_of $e); do m=${e}_l2o_fixed2; k=$spec; case $spec in both:*) m=${e}_l2o_fact_uni_resid; k=${spec#both:};; esac; dcell $m $k
    if [ -f $HEAD ]; then $P -c "import json,sys; j=json.load(open(sys.argv[1])); print('HEADJSON', sys.argv[2], sys.argv[3], 'steps', j.get('steps_done'), '/', j.get('steps_planned'), 'sec', round(j.get('train_seconds', 0)), 'din', j.get('din'))" $HEAD.json $m $k
      if [ -n "${SMOKE:-}" ]; then enccheck $HEAD $H/ckpts/$e/${m}_fd2/seed42/${m}_fd2_object.ckpt || rc=1   # loading exactly as the planner hook does, gradient to the inputs
        $P -c "
import importlib.util as u, torch
sp = u.spec_from_file_location('_distheads', '$LIB'); mm = u.module_from_spec(sp); sp.loader.exec_module(mm)
h, ck = mm.load_head('$HEAD', kind='$k'); x = torch.randn(2, 5, ck['din'], requires_grad=True); g = torch.randn(2, 1, ck['din'])
d = h.distance(x, g.expand_as(x)) ** $POW; d.sum().backward(); print('HOOKOK', '$m', '$k', tuple(d.shape), float(x.grad.abs().sum()) > 0)" 2>&1 | grep -v -i warn | tail -2; fi
    else echo "missing head $m $k"; rc=1; fi; done
  return $rc; }
step_td1train() {  # in-model distance: the plain arm's own train_l3 arguments + --tdist_weight 1.0 (as l2o_fixed2_td1 / fourroom_l2o_fixed2_td1); resumes from resume.pt
  local pids="" rc=0 e name args; cd $R/h_jepa; export OMP_NUM_THREADS=3
  while IFS='|' read -r e name args; do [ -z "$name" ] && continue; case " ${ENVS:-pusht cube scene} " in *" $e "*) ;; *) continue;; esac
    if [ -n "${SMOKE:-}" ]; then args=$(echo "$args" | sed "s|--cache [^ ]*|--cache $H/l3cache/${e}_l1_val.pt|; s|--out_root [^ ]*|--out_root $D/smoke_ckpts|"); args="$args --epochs 1 --steps_per_epoch 60 --log_every 20"; rm -rf $D/smoke_ckpts/$name
      TL_DEV=cpu TRAIN_SEED=42 $P train_l3.py --name $name --seed 42 $args 2>&1 | grep -v -i "warn\|deprecat" | grep -E "temporal-distance|Epoch|rror|Trace|DONE|saved" | cut -c1-400 | sed "s/^/[$name] /"; ls $D/smoke_ckpts/$name/seed42/ 2>/dev/null | tr '\n' ' '; [ -f $D/smoke_ckpts/$name/seed42/DONE ] && echo "TD1SMOKE OK $name" || { echo "TD1SMOKE FAIL $name"; rc=1; }; continue; fi
    [ -f $H/ckpts/$e/$name/seed42/DONE ] && { echo "already finished: $name"; continue; }
    ( TRAIN_SEED=42 $P train_l3.py --name $name --seed 42 $args 2>&1 | grep --line-buffered -v -i "warn\|deprecat" | sed -u "s/^/[$name] /" | cut -c1-400 ) & pids="$pids $!"
  done < $D/td1_specs.txt
  [ -n "${SMOKE:-}" ] && return $rc
  ( while sleep 600; do nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader | sed 's/^/[gpu] /'; done ) & mon=$!
  for p in $pids; do wait $p || rc=1; done; kill $mon 2>/dev/null
  for e in ${ENVS:-pusht cube scene}; do [ -f $H/ckpts/$e/${e}_l2o_fixed2_td1/seed42/DONE ] || rc=1; done; return $rc; }
step_twins() { local rc=0 e A; for e in ${ENVS:-pusht cube scene}; do A=${e}_l2o_fixed2_td1; [ -f $H/ckpts/$e/$A/seed42/DONE ] || { echo "not trained: $A"; rc=1; continue; }
    [ -f $H/ckpts/$e/${A}_fd2/seed42/${A}_fd2_object.ckpt ] || CUDA_VISIBLE_DEVICES= CKPT_SEED=42 HJEPA_CKPT_ENV=$e $P $R/h_jepa/make_forced_dur.py $A ${A}_fd2 2 2>&1 | tail -2
    ls -la $H/ckpts/$e/${A}_fd2/seed42/${A}_fd2_object.ckpt || rc=1; done; return $rc; }
cfgs_of() { case $1 in scene) echo "scene_l2_seg scene_l2_seg_o80";; *) echo "${1}_l2_seg";; esac; }
step_td1eval() { local rc=0 e c; for e in ${ENVS:-pusht cube}; do for c in $(cfgs_of $e); do evalrun ${e}_l2o_fixed2_td1 - $c $c "" "42 43 44" || rc=1; done; done; return $rc; }
step_headeval() { local rc=0 e=${UNIT:?} c spec m k; for c in $(cfgs_of $e); do for spec in $(kinds_of $e); do m=${e}_l2o_fixed2; k=$spec; case $spec in both:*) m=${e}_l2o_fact_uni_resid; k=${spec#both:};; esac
    evalrun $m $k $c $c "" "42 43 44" || rc=1; done; done; return $rc; }
step_antd5() { evalrun ${FULL:?} t2g ant_l2_seg_d5 ant_l2_seg_d5 "" "42 43 44"; }
step_evalone() { evalrun ${FULL:?} ${KIND:?} ${EVALCFG:?} ${TAG:-$EVALCFG} "${OVERRIDES:-}" "${PSEEDS:-42 43 44}"; }   # one cell, three planner seeds on one GPU
step_scenelong() {  # OFF = 160 | 240 raw steps. Scene long goals: scene_l2_seg planner, task file and offset by override, step budget = 1.5 x offset (as 20->30, 80->120).
  local off=${OFF:?} rc=0 a k f=assets/eval_trajs/scene/goal_offset_${OFF}_val.pt; [ -f $R/h_jepa/$f ] || { echo "no task file $f"; return 3; }
  [ -f $D/scene_long/SMOKE_OK ] || { echo "the long-goal CPU smoke has not passed (scene_long/SMOKE_OK missing): not running"; return 3; }
  local ov="load_eval_trajs_path=$f eval.goal_offset_steps=$off eval.eval_budget=$((off * 3 / 2))" tb=scene_l2_seg_o$off
  for a in fixed2 rand_uni fact_fixed2_resid fact_uni_resid; do evalrun scene_l2o_$a - scene_l2_seg $tb "$ov" "42 43 44" || rc=1; done
  for k in qrl crl hilp t2g podreg; do evalrun scene_l2o_fixed2 $k scene_l2_seg $tb "$ov" "42 43 44" || rc=1; done
  for k in qrl t2g; do evalrun scene_l2o_fact_uni_resid $k scene_l2_seg $tb "$ov" "42 43 44" || rc=1; done; return $rc; }
step_antheads() {  # Dec 17: AntMaze CRL and HILP heads on the plain model's level-2 latents (training split cache dist_ant_s42_l2z_train.pt), snapshot code and defaults as the Bursting kit
  local pids="" rc=0 k ztr=$H/l3cache/dist_ant_s42_l2z_train.pt zva=$H/l3cache/dist_ant_s42_l2z_val.pt
  [ -n "${SMOKE:-}" ] && { ztr=$B/podist/smoke/ant_train.pt; zva=$B/podist/smoke/ant_val.pt; }
  for k in crl hilp; do dcell l2o_fixed2 $k; [ -f $HEAD ] && { echo "done: $k"; continue; }; mkdir -p $(dirname $HEAD)
    ( cd $SNAP; OMP_NUM_THREADS=2 $P train_heads.py --kind $k --cache $ztr --val_cache $zva --out $HEAD --max_minutes 400 $DEVA ${SMOKE:+--smoke} > $(dirname $HEAD)/train.log 2>&1; r=$?
      grep -E "^(HEAD|VAL|SAVED)|time cap|rror|Trace" $(dirname $HEAD)/train.log | sed "s/^/[ant $k] /" | cut -c1-500; exit $r ) & pids="$pids $!"; done
  for p in $pids; do wait $p || rc=1; done
  for k in crl hilp; do dcell l2o_fixed2 $k; [ -f $HEAD ] || { echo "missing head ant $k"; rc=1; continue; }
    $P -c "import json,sys; j=json.load(open(sys.argv[1])); print('HEADJSON ant', sys.argv[2], 'steps', j.get('steps_done'), '/', j.get('steps_planned'), 'sec', round(j.get('train_seconds', 0)))" $HEAD.json $k
    enccheck $HEAD $H/ckpts/ant/l2o_fixed2_fd2/seed42/l2o_fixed2_fd2_object.ckpt || rc=1
    [ -n "${SMOKE:-}" ] && $P -c "
import importlib.util as u, torch
sp = u.spec_from_file_location('_distheads', '$LIB'); mm = u.module_from_spec(sp); sp.loader.exec_module(mm)
h, ck = mm.load_head('$HEAD', kind='$k'); x = torch.randn(2, 5, ck['din'], requires_grad=True); g = torch.randn(2, 1, ck['din'])
d = h.distance(x, g.expand_as(x)) ** 2; d.sum().backward(); print('HOOKOK ant', '$k', tuple(d.shape), float(x.grad.abs().sum()) > 0)" 2>&1 | grep -v -i warn | tail -1; done
  return $rc; }
