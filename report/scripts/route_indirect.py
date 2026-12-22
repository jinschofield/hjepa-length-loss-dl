"""Share of the route during which the goal state does not change although the agent moves (21 Dec). No model is used.
Run: /scratch/js16012/envs/hjepa/bin/python report/scripts/route_indirect.py
agent = the part of the physical state that the actions drive (the body of the agent or the arm);
goal  = the part of the physical state that the goal is defined on.
A step counts as moving if its length is above 5% of the largest step of that part on the route.
idle share = share of the steps with a moving agent at which the goal state does not move.
Same routes as route_straightness.py."""
import json, os
import h5py, numpy as np
A = "/scratch/js16012/hjepa_home"
def load(f, key, cols, win):
    with h5py.File(f"{A}/{f}", "r") as h:
        x = np.asarray(h[key], dtype=np.float64); L = np.asarray(h["ep_len"]); O = np.asarray(h["ep_offset"])
    if cols is not None: x = x[:, cols]
    out = []
    for o, l in zip(O, L):
        e = x[o:o + l]
        out += [e] if win is None else [e[i:i + win + 1] for i in range(0, l - win - 1, win)]
    return out
S = {  # env: (file, agent key, agent cols, goal key, goal cols, window)
 "AntMaze": ("evaltraj_ant.h5", "qpos", list(range(7, 15)), "xy", None, None),
 "FourRoom": ("evaltraj_fourroom.h5", "xy", None, "xy", None, None),
 "Push-T": ("evaltraj_pusht.h5", "state", [0, 1], "state", [2, 3, 4], None),
 "Scene": ("visual_scene_play_val.h5", "qpos", list(range(0, 14)), "qpos", list(range(14, 25)), 20),
 "Cube": ("evaltraj_cube.h5", "proprio_effector_pos", None, "privileged_block_0_pos", None, None),
}
out = {}
for e, (f, ak, ac, gk, gc, w) in S.items():
    ag, go = load(f, ak, ac, w), load(f, gk, gc, w)
    sa, sg = np.concatenate(ag).std(0), np.concatenate(go).std(0)
    sa[sa < 1e-9] = 1; sg[sg < 1e-9] = 1
    idle = []
    for a, g in zip(ag, go):
        da = np.linalg.norm(np.diff(a / sa, axis=0), axis=1); dg = np.linalg.norm(np.diff(g / sg, axis=0), axis=1)
        am = da > 0.05 * da.max() if da.max() > 0 else np.zeros_like(da, bool)
        gm = dg > 0.05 * dg.max() if dg.max() > 1e-9 else np.zeros_like(dg, bool)
        if am.sum(): idle.append(float(np.mean(~gm[am])))
    out[e] = dict(n=len(idle), idle_median=float(np.median(idle)), idle_mean=float(np.mean(idle)))
    print(f"{e:9s} n={len(idle):5d} idle share median {out[e]['idle_median']:.3f} mean {out[e]['idle_mean']:.3f}")
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures", "numbers_route_indirect.json"), "w"), indent=1)
