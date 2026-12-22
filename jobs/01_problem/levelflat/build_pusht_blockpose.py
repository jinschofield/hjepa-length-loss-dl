"""Dec 17: derived files for the Push-T distance curve against BLOCK displacement (read-only on the sources).
xy := [block x, block y, R * unwrapped block angle] (R px per radian; R = 0 gives position only). h5py + numpy only."""
import h5py, numpy as np, sys
H = "/scratch/js16012/hjepa_home"; O = f"{H}/diag_derived"
for R, tag in ((50.0, "pose"), (0.0, "pos")):
    for src, dst in ((f"{H}/pusht_expert_val.h5", f"{O}/pusht_block{tag}_val.h5"), (f"{H}/evaltraj_pusht.h5", f"{O}/evaltraj_pusht_block{tag}.h5")):
        f = h5py.File(src, "r"); st = f["state"][:].astype(np.float64); off = f["ep_offset"][:]; ln = f["ep_len"][:]
        xy = np.zeros((len(st), 3))
        for o, n in zip(off, ln):
            s = st[o:o + n]; xy[o:o + n] = np.c_[s[:, 2], s[:, 3], R * np.unwrap(s[:, 4])]
        with h5py.File(dst, "w") as g:
            g["xy"] = xy; g["ep_offset"] = off; g["ep_len"] = ln
        d = np.array([np.linalg.norm(xy[o + n - 1] - xy[o]) for o, n in zip(off, ln)])
        step = np.concatenate([np.linalg.norm(xy[o + 5:o + n:5] - xy[o:o + n - 5:5], axis=1) for o, n in zip(off, ln)])
        print(tag, src.split("/")[-1], "episodes", len(off), "len", int(np.median(ln)), "| start-to-end displacement px: median %.1f, quartiles %.1f %.1f | per level-1 step: median %.2f, mean %.2f, share zero %.2f" % (np.median(d), *np.percentile(d, [25, 75]), np.median(step), step.mean(), (step < 0.5).mean()))
