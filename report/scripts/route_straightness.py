"""Straightness of the recorded routes of the evaluation tasks (21 Dec). No model is used.
Run: /scratch/js16012/envs/hjepa/bin/python report/scripts/route_straightness.py
For each route, in a physical state whose dimensions are divided by their standard deviation over all routes of the environment:
  straightness = straight distance from start to goal / length of the route (1 = a straight line);
  backtracking = share of the moving steps at which the straight distance to the goal grows.
Two states: "full" (agent and objects) and "goal" (only what the goal is defined on).
AntMaze, FourRoom, Push-T, Cube: the 50 stored evaluation routes (assets evaltraj_*.h5).
Scene: every window of 20 steps (the goal offset of the evaluation) of the validation recordings, taken every 20 steps,
because the stored list of the 50 Scene tasks is a torch file."""
import json, os, sys
import h5py, numpy as np
A = "/scratch/js16012/hjepa_home"

def routes(f, key, cols=None, win=None):
    with h5py.File(f"{A}/{f}", "r") as h:
        x = np.asarray(h[key], dtype=np.float64); L = np.asarray(h["ep_len"]); O = np.asarray(h["ep_offset"])
    if cols is not None: x = x[:, cols]
    out = []
    for o, l in zip(O, L):
        e = x[o:o + l]
        if win is None: out.append(e)
        else: out += [e[i:i + win + 1] for i in range(0, l - win - 1, win)]
    return out

def measure(rs):
    sd = np.concatenate(rs).std(0); keep = sd > 1e-9
    st, bt, still = [], [], 0
    for r in rs:
        r = r[:, keep] / sd[keep]
        step = np.linalg.norm(np.diff(r, axis=0), axis=1); d = np.linalg.norm(r - r[-1], axis=1)
        if step.sum() < 1e-6 or d[0] < 1e-6: still += 1; continue
        mv = step > 1e-3 * step.max()
        st.append(d[0] / step.sum()); bt.append(float(np.mean(np.diff(d)[mv] > 0)))
    return dict(n=len(st), still=still, straight_median=float(np.median(st)), straight_mean=float(np.mean(st)),
                back_median=float(np.median(bt)), back_mean=float(np.mean(bt)))

S = {
 "AntMaze": dict(full=("evaltraj_ant.h5", "qpos", None, None), goal=("evaltraj_ant.h5", "xy", None, None)),
 "FourRoom": dict(full=("evaltraj_fourroom.h5", "xy", None, None), goal=("evaltraj_fourroom.h5", "xy", None, None)),
 "Push-T": dict(full=("evaltraj_pusht.h5", "state", [0, 1, 2, 3, 4], None), goal=("evaltraj_pusht.h5", "state", [2, 3, 4], None)),
 "Scene": dict(full=("visual_scene_play_val.h5", "qpos", None, 20), goal=("visual_scene_play_val.h5", "qpos", list(range(14, 25)), 20)),
 "Cube": dict(full=("evaltraj_cube.h5", "qpos", None, None), goal=("evaltraj_cube.h5", "privileged_block_0_pos", None, None)),
}
out = {e: {k: measure(routes(*v)) for k, v in d.items()} for e, d in S.items()}
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures", "numbers_route_straightness.json"), "w"), indent=1)
for e, d in out.items():
    for k, m in d.items(): print(f"{e:9s} {k:5s} n={m['n']:5d} still={m['still']:5d} straight med {m['straight_median']:.3f} mean {m['straight_mean']:.3f} | back med {m['back_median']:.3f} mean {m['back_mean']:.3f}")
