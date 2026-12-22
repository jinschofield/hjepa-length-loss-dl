"""Dec 9: level-1 caches of the 50 Push-T / Cube evaluation tasks (pusht_l2_seg: pusht/goal_offset_75_val.pt; cube_l2_seg: ogbench/goal_offset_20_pickup_val.pt),
for diag_lenmech_k.py.  Same route as prior_fit_eval.py used for evaltraj_{ant,fourroom}: an h5 of the task trajectories, then
l3_cache.encode_level2_episodes(level=1) with the {env}_hjepa_l2 model on the CPU.  The tasks are windows of the validation episodes;
the stored windows stop one frame before the goal, so each window is cut from the validation h5 from the start step to the goal
frame (start + goal_offset) plus frameskip-1 rows, so the goal frame is a level-1 frame.  Checks: the window's actions equal the stored
task actions; a validation episode encoded by this route equals the existing {env}_l1_val.pt cache.  Analysis only.  usage: ENV"""
import os, sys, numpy as np, torch, h5py
R = "/scratch/js16012/H-JEPA_official/h_jepa"; sys.path.insert(0, R); os.chdir(R)
import l3_cache as LC, main_hjepa as M
from omegaconf import OmegaConf
from train_l3 import Cache
H = os.environ["HJEPA_HOME"]; env = sys.argv[1]
TRAJ, VALH5, EPK = {"pusht": ("pusht/goal_offset_75_val.pt", "pusht_expert_val.h5", "episode_idx"),
                    "cube": ("ogbench/goal_offset_20_pickup_val.pt", "cube_single_expert_val.h5", "ep_idx")}[env]
cfg = LC.load_train_config(f"{env}_hjepa_l2_seg"); OmegaConf.set_struct(cfg, False)
d = torch.load(f"{R}/assets/eval_trajs/{TRAJ}", map_location="cpu", weights_only=False); tasks = d["data"]; off = int(np.asarray(d["goal_offset_steps"]).reshape(-1)[0])
fv = h5py.File(f"{H}/{VALH5}", "r"); EO, EL = fv["ep_offset"][:], fv["ep_len"][:]; cols = [k for k in fv.keys() if k not in ("ep_len", "ep_offset") and fv[k].dtype != object]
name = f"evaltraj_{env}"; path = f"{H}/{name}.h5"
model = torch.load(f"{H}/ckpts/{env}/{env}_hjepa_l2/seed42/{env}_hjepa_l2_object.ckpt", map_location="cpu", weights_only=False).eval()
print(env, "tasks", len(tasks), "goal_offset", off, "columns", cols, flush=True)
if not os.path.exists(path):
    rows, lens, pad = [], [], 0
    for i, t in enumerate(tasks):
        e = int(np.asarray(t[EPK]).reshape(-1)[0]); s = int(np.asarray(t["step_idx"]).reshape(-1)[0]); T = len(np.asarray(t["action"]))
        assert np.asarray(t[EPK]).reshape(-1).tolist() == [e] * T, "task spans two episodes"
        a = fv["action"][EO[e] + s : EO[e] + s + T]; assert np.allclose(a, np.asarray(t["action"]), atol=1e-5), f"task {i}: window actions differ"
        n = off + 1; want = n + 8   # rows past the goal (frameskip padding); trimmed to what the episode holds, then padded by repetition
        idx = np.arange(s, s + want); pad += int((idx >= EL[e]).sum()); idx = np.minimum(idx, EL[e] - 1); rows.append(EO[e] + idx); lens.append(want)
    allr = np.concatenate(rows); order = np.argsort(allr, kind="stable"); inv = np.empty_like(order); inv[order] = np.arange(len(order)); ur, ui = np.unique(allr, return_inverse=True)
    with h5py.File(path + ".part", "w") as f:
        for k in cols:
            v = fv[k][ur][ui]; f.create_dataset(k, data=v, chunks=((50,) + v.shape[1:]) if k == "pixels" else None)
        f.create_dataset("ep_len", data=np.asarray(lens, np.int32)); f.create_dataset("ep_offset", data=np.concatenate([[0], np.cumsum(lens)[:-1]]).astype(np.int64))
    os.replace(path + ".part", path); print(env, "wrote", path, "episodes", len(lens), "rows", int(np.sum(lens)), "padded rows", pad, flush=True)
fv.close(); out = f"{H}/l3cache/{name}_l1.pt"
cfg.data.dataset.val_name = name
if "val_total_transitions" in cfg.data.dataset: del cfg.data.dataset["val_total_transitions"]
train, val = LC.build_datasets(cfg, H); fs = val.level1["frameskip"]; print("frameskip", fs, flush=True)
# trim each episode's usable length so the last level-1 frame is the goal: T*fs rows with (T-1)*fs = off
assert off % fs == 0, f"goal offset {off} not a multiple of frameskip {fs}"
Tw = off // fs + 1; val.lengths = np.minimum(np.asarray(val.lengths), Tw * fs)
per_ep = LC.encode_level2_episodes(model, val, list(range(len(tasks))), "cpu", 4, M._normalize_uint8_images_on_device, level=1); packed = LC.pack(per_ep)
torch.save(packed, out); print(env, "cached", len(packed["eps"]), "episodes", tuple(packed["emb"].shape), "T2", sorted(set(int(x) for x in packed["T2"])), flush=True)
# check: this route reproduces the existing validation cache on one episode
vc = Cache(f"{H}/l3cache/{env}_l1_val.pt", "cpu"); e0 = sorted(vc.eps)[0]
cfg.data.dataset.val_name = VALH5[:-3]; _, val2 = LC.build_datasets(cfg, H)
chk = LC.encode_level2_episodes(model, val2, [e0], "cpu", 1, M._normalize_uint8_images_on_device, level=1)[e0][0].float(); ref = vc.episode(e0)[0]
m = min(len(chk), len(ref)); print("check vs", f"{env}_l1_val.pt", "episode", e0, "len", len(chk), len(ref), "max abs diff", float((chk[:m] - ref[:m]).abs().max()), "ref scale", float(ref.abs().mean()), flush=True)
