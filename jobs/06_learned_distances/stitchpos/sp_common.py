"""Dec 16: shared helpers for the stitched-positives experiment (AntMaze ground truth: xy and a maze geodesic built from the data)."""
import numpy as np, h5py

H = "/scratch/js16012/hjepa_home"
H5 = {"train": f"{H}/visual_antmaze_medium_explore_stitch_train.h5", "val": f"{H}/visual_antmaze_medium_stitch_val.h5"}


def state_xy(split, eps, T):
    """xy (N, 2) of every level-1 step of the cache episodes (frame = ep_offset + t * (ep_len // T), as diag_wpxy.py)."""
    with h5py.File(H5[split], "r") as f:
        xy = f["xy"][:]; off = f["ep_offset"][:]; ln = f["ep_len"][:]
    out = []
    for e, t in zip(eps, T):
        fs = int(ln[e]) // int(t); out.append(xy[off[e] + np.arange(int(t)) * fs])
    return np.concatenate(out).astype(np.float32)


class Geo:
    """Maze geodesic from the data only: 1-unit grid cells visited by the TRAINING xy are free; 8-connected shortest paths."""
    def __init__(self, xy_train, res=1.0, min_count=20):
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import shortest_path
        self.res = res; self.lo = np.floor(xy_train.min(0) / res).astype(int); ij = np.floor(xy_train / res).astype(int) - self.lo
        self.shape = ij.max(0) + 1; cnt = np.zeros(self.shape, int); np.add.at(cnt, (ij[:, 0], ij[:, 1]), 1); self.free = cnt >= min_count
        idx = -np.ones(self.shape, int); idx[self.free] = np.arange(self.free.sum()); self.idx = idx; r, c, w = [], [], []
        for i, j in zip(*np.nonzero(self.free)):
            for di, dj in ((1, 0), (0, 1), (1, 1), (1, -1)):
                a, b = i + di, j + dj
                if 0 <= a < self.shape[0] and 0 <= b < self.shape[1] and self.free[a, b]:
                    if di and dj and not (self.free[i + di, j] and self.free[i, j + dj]): continue          # no corner cutting
                    r.append(idx[i, j]); c.append(idx[a, b]); w.append(res * (di * di + dj * dj) ** 0.5)
        n = int(self.free.sum()); self.D = shortest_path(coo_matrix((w, (r, c)), shape=(n, n)), directed=False)
        self.free_ij = np.stack(np.nonzero(self.free), 1)

    def cell(self, xy):
        ij = np.clip(np.floor(xy / self.res).astype(int) - self.lo, 0, self.shape - 1); k = self.idx[ij[:, 0], ij[:, 1]]
        bad = k < 0
        if bad.any():                                                                             # snap unseen cells to the nearest free cell
            d = ((ij[bad][:, None, :] - self.free_ij[None]) ** 2).sum(-1); k[bad] = self.idx[tuple(self.free_ij[d.argmin(1)].T)]
        return k

    def dist(self, xy_a, xy_b):
        return self.D[self.cell(xy_a), self.cell(xy_b)].astype(np.float32)
