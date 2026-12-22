#!/bin/bash
#SBATCH --account=torch_pr_1492_general
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=00:15:00
#SBATCH --job-name=bm16_scene_tasks
#SBATCH --output=/scratch/js16012/tmp/bypass/bm16/logs/%x_%j.out
cd /scratch/js16012/H-JEPA_official/h_jepa
CUDA_VISIBLE_DEVICES= /scratch/js16012/envs/hjepa/bin/python - <<'P'
import torch, numpy as np, json, collections
out = {}
for off in (20, 80):
    p = torch.load(f'assets/eval_trajs/scene/goal_offset_{off}_val.pt', map_location='cpu', weights_only=False)
    rows = []
    for ep in p['data']:
        q = np.asarray(ep['qpos'], dtype=np.float64); b = np.asarray(ep['button_states'], dtype=np.float64)
        d = {'cube': float(np.linalg.norm(q[-1, 14:17] - q[0, 14:17])) > 0.04, 'button0': bool(b[-1, 0] != b[0, 0]), 'button1': bool(b[-1, 1] != b[0, 1]),
             'drawer': abs(q[-1, 23] - q[0, 23]) > 0.04, 'window': abs(q[-1, 24] - q[0, 24]) > 0.04}
        d = {k: bool(v) for k, v in d.items()}
        d['n'] = sum(d.values()); d['cube_dist'] = float(np.linalg.norm(q[-1, 14:17] - q[0, 14:17]))
        d['button_toggles_on_route'] = int((np.abs(np.diff(b, axis=0)) > 0).sum()); d['arm_only'] = d['n'] == 0
        rows.append(d)
    n = [r['n'] for r in rows]
    s = {'tasks': len(rows), 'hist_n_subtasks_changed': dict(sorted(collections.Counter(n).items())), 'mean_n': float(np.mean(n)),
         'share_each': {k: float(np.mean([r[k] for r in rows])) for k in ('cube', 'button0', 'button1', 'drawer', 'window')},
         'median_cube_dist': float(np.median([r['cube_dist'] for r in rows])), 'mean_button_toggles_on_route': float(np.mean([r['button_toggles_on_route'] for r in rows])),
         'task_info': {k: (v if isinstance(v, (int, float, str, bool, type(None))) else str(v)[:200]) for k, v in p['task_info'].items()}}
    out[f'o{off}'] = {'summary': s, 'tasks': rows}; print(off, json.dumps(s, indent=1))
json.dump(out, open('/scratch/js16012/tmp/bypass/bm16/scene_task_subtasks.json', 'w'), indent=1)
P
