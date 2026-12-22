"""Periodic patterns in the physical state of each environment (21 Dec). No model is used.
Run: /scratch/js16012/envs/hjepa/bin/python report/scripts/state_periodicity.py
For each recorded validation episode and each state dimension: remove the linear trend, take the power spectrum over a
window of 64 steps, and record (a) the share of the power in the strongest frequency (with its two neighbors) and
(b) that frequency. Per environment: the mean share over dimensions and windows, weighted by the variance of the dimension,
and the number of distinct strongest frequencies among the dimensions whose share is above 0.5."""
import json, os
import h5py, numpy as np
A = "/scratch/js16012/hjepa_home"; W = 64
S = {"AntMaze": ("visual_antmaze_medium_stitch_val.h5", "qpos", None), "FourRoom": ("fourroom_tp35_d1_val.h5", "xy", None),
     "Push-T": ("pusht_expert_val.h5", "state", [0, 1, 2, 3, 4]), "Scene": ("visual_scene_play_val.h5", "qpos", None),
     "Cube": ("cube_single_expert_val.h5", "qpos", None)}
out = {}
for e, (f, k, c) in S.items():
    with h5py.File(f"{A}/{f}", "r") as h:
        L = np.asarray(h["ep_len"]); O = np.asarray(h["ep_offset"]); n = min(len(L), 100)
        x = np.asarray(h[k][: O[n - 1] + L[n - 1]], dtype=np.float64)
    if c is not None: x = x[:, c]
    sd = x.std(0); keep = sd > 1e-9; x = x[:, keep] / sd[keep]
    sh, fr, wt = [], [], []
    t = np.arange(W)
    for o, l in zip(O[:n], L[:n]):
        for i in range(0, l - W, W):
            w = x[o + i:o + i + W]
            w = w - np.polyval(np.polyfit(t, w, 1), t[:, None]) if False else w - (np.outer(t, np.polyfit(t, w, 1)[0]) + np.polyfit(t, w, 1)[1])
            P = np.abs(np.fft.rfft(w, axis=0))[1:] ** 2; tot = P.sum(0)
            j = P.argmax(0); s = np.array([P[max(a - 1, 0):a + 2, d].sum() for d, a in enumerate(j)]) / np.maximum(tot, 1e-12)
            sh.append(s); fr.append(j + 1); wt.append(tot)
    sh, fr, wt = np.array(sh), np.array(fr), np.array(wt)
    share = float((sh * wt).sum() / wt.sum())
    dim_share = (sh * wt).sum(0) / np.maximum(wt.sum(0), 1e-12)
    dim_freq = np.array([np.bincount(fr[:, d]).argmax() for d in range(fr.shape[1])])
    strong = dim_share > 0.5
    fast = float(((sh * wt) * (fr >= 4)).sum() / wt.sum())
    out[e] = dict(windows=len(sh), dims=int(keep.sum()), periodic_share=share, share_in_cycles_of_16_steps_or_less=fast,
                  distinct_frequencies=int(len(set(dim_freq[strong & (dim_freq >= 4)]))), dims_fast_periodic=int((strong & (dim_freq >= 4)).sum()))
    print(e, out[e])
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures", "numbers_state_periodicity.json"), "w"), indent=1)
