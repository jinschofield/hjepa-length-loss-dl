"""Dec 16: control (b2) features. 16x16x3 average-pooled pixels of every level-1 step of the TRAINING split (frame = ep_offset + 5 t).
No model. Output {x (N, 768) fp16} aligned with the level-2 cache."""
import os, sys, time, numpy as np, torch
from multiprocessing import Pool
H = "/scratch/js16012/hjepa_home"; SRC = f"{H}/visual_antmaze_medium_explore_stitch_train.h5"


def work(args):
    try: import hdf5plugin  # noqa
    except Exception: pass
    import h5py
    lo, hi, off, ln, T = args; out = []
    with h5py.File(SRC, "r") as f:
        px = f["pixels"]
        for e in range(lo, hi):
            fr = px[off[e] : off[e] + ln[e]][:: ln[e] // T][:T]                                      # (T, 64, 64, 3)
            out.append(fr.reshape(T, 16, 4, 16, 4, 3).astype(np.float32).mean((2, 4)).reshape(T, -1) / 255.0)
    return np.concatenate(out).astype(np.float16)


if __name__ == "__main__":
    import h5py
    out = sys.argv[1]; nmax = int(sys.argv[2]) if len(sys.argv) > 2 else 0; t0 = time.time()
    d = torch.load(f"{H}/l3cache/dist_ant_s42_l2z_train.pt", map_location="cpu", weights_only=False); eps, T = np.asarray(d["eps"]), np.asarray(d["T"]); del d
    assert (eps == np.arange(len(eps))).all() and (T == T[0]).all(); n = nmax or len(eps)
    with h5py.File(SRC, "r") as f: off, ln = f["ep_offset"][:], f["ep_len"][:]
    jobs = [(lo, min(lo + 100, n), off, ln, int(T[0])) for lo in range(0, n, 100)]
    with Pool(int(os.environ.get("NW", 14))) as p: parts = p.map(work, jobs, chunksize=1)
    x = torch.from_numpy(np.concatenate(parts)); torch.save({"x": x, "n_eps": n}, out + ".tmp"); os.replace(out + ".tmp", out)
    print(f"PIX saved {out} {tuple(x.shape)} in {time.time() - t0:.0f}s", flush=True)
