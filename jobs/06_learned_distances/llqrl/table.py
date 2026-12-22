"""Dec 13 llqrl: per-planner-seed tables vs references + pre-registered paired bootstrap. Light (no torch)."""
import json, os, re, numpy as np
H = "/scratch/js16012/hjepa_home"; B = "/scratch/js16012/burst_results"; PS = (42, 43, 44)
def succ(d):
    out = []
    for s in PS:
        f = f"{d}/p{s}/metrics.yaml"
        if not os.path.exists(f): return None
        txt = open(f).read(); ep = re.search(r"episode_successes:\n((?:- .*\n)+)", txt)
        out.append([l.strip() == "- true" for l in ep.group(1).splitlines()])
    return np.array(out, float)  # (3, 50)
def rate(a): return "/".join(f"{100*x:.0f}" for x in a.mean(1)) + f" = {100*a.mean():.1f}"
def boot(pairs, n=10000, seed=0):
    rng = np.random.default_rng(seed); diffs = []
    for _ in range(n):
        ts = rng.integers(0, len(pairs), len(pairs)) if len(pairs) > 1 else [0]; v = []
        for t in ts:
            a, b = pairs[t]; idx = rng.integers(0, a.shape[1], a.shape[1]); v.append(a[:, idx].mean() - b[:, idx].mean())
        diffs.append(np.mean(v))
    d = np.mean([a.mean() - b.mean() for a, b in pairs]); lo, hi = np.percentile(diffs, [2.5, 97.5]); return 100 * d, 100 * lo, 100 * hi
rows = [  # name, new dir, reference dir, reference label
    ("AntMaze s42 normal", f"{H}/results/l2o_rand_uni_fd2/ant_l2_seg_dc_qrl", f"{B}/l2o_fixed2_fd2/ant_l2_seg_dc_qrl", "plain+QRL", f"{H}/results/l2o_rand_uni_fd2/ant_l2_seg"),
    ("AntMaze s43 normal", f"{H}/results/l2o_rand_uni_ts43_fd2/ant_l2_seg_dc_qrl", f"{B}/l2o_fixed2_ts43_fd2/ant_l2_seg_dc_qrl", "plain+QRL", f"{H}/results/l2o_rand_uni_ts43_fd2/ant_l2_seg"),
    ("AntMaze s44 normal", f"{H}/results/l2o_rand_uni_ts44_fd2/ant_l2_seg_dc_qrl", f"{B}/l2o_fixed2_ts44_fd2/ant_l2_seg_dc_qrl", "plain+QRL", f"{H}/results/l2o_rand_uni_ts44_fd2/ant_l2_seg"),
    ("FourRoom s42 normal", f"{H}/results/fourroom_l2o_rand_uni_fd2/fourroom_l2_seg_dc_qrl", f"{B}/fourroom_l2o_fixed2_fd2/fourroom_l2_seg_dc_qrl", "plain+QRL", f"{H}/results/fourroom_l2o_rand_uni_fd2/fourroom_l2_seg"),
    ("AntMaze s42 far d5", f"{H}/results/l2o_rand_uni_fd2/ant_l2_seg_d5_dc_qrl", f"{B}/l2o_fixed2_fd2/ant_l2_seg_d5_dc_qrl", "plain+QRL", f"{H}/results/l2o_rand_uni_fd2/ant_l2_seg_d5"),
    ("FourRoom s42 far c3", f"{H}/results/fourroom_l2o_rand_uni_fd2/far_c3_dc_qrl", f"{B}/fourroom_l2o_fixed2_fd2/far_c3_dc_qrl", "plain+QRL", f"{H}/results/fourroom_l2o_rand_uni_fd2/cpu_c3"),
    ("Push-T s42", f"{H}/results/pusht_l2o_fixed2_fd2/pusht_l2_seg_dc_qrl", f"{H}/results/pusht_l2o_fixed2_fd2/pusht_l2_seg", "plain", None),
    ("Cube s42", f"{H}/results/cube_l2o_fixed2_fd2/cube_l2_seg_dc_qrl", f"{H}/results/cube_l2o_fixed2_fd2/cube_l2_seg", "plain", None),
]
res = {}; antpairs = []
for name, new, ref, lab, ll in rows:
    a, b = succ(new), succ(ref)
    if a is None: print(f"{name}: pending"); continue
    c = succ(ll) if ll else None
    d = boot([(a, b)]); res[name] = dict(new=a.mean(1).tolist(), ref=b.mean(1).tolist(), diff_ci=d)
    print(f"{name}: new {rate(a)} | {lab} {rate(b)}" + (f" | LL alone {rate(c)}" if c is not None else "") + f" | diff {d[0]:+.1f} [{d[1]:+.1f}, {d[2]:+.1f}]")
    if name.startswith("AntMaze s4") and "normal" in name: antpairs.append((a, b))
if len(antpairs) == 3:
    d = boot(antpairs); res["AntMaze 3x3"] = d; print(f"AntMaze 3x3 LL+QRL - plain+QRL: {d[0]:+.1f} [{d[1]:+.1f}, {d[2]:+.1f}]")
heads = {}
for u in ["l2o_rand_uni", "l2o_rand_uni_ts43", "l2o_rand_uni_ts44", "fourroom_l2o_rand_uni", "pusht_l2o_fixed2", "cube_l2o_fixed2"]:
    f = f"{H}/distheads_llqrl/{u}/qrl/head.pt.json"
    if os.path.exists(f):
        m = json.load(open(f)); v = m["val"]; heads[u] = dict(steps=m["steps_done"], hours=m["train_seconds"] / 3600, sp_head=v["spearman_head_vs_steps"], sp_lat=v["spearman_latent_vs_steps"],
            flat={k: v[k] for k in v if k.startswith("flat")})
        print(f"head {u}: steps {m['steps_done']} {m['train_seconds']/3600:.1f} h | Spearman head {v['spearman_head_vs_steps']:.3f} latent {v['spearman_latent_vs_steps']:.3f} | " +
              " ".join(f"{k} head {x['head_cost_share_one_step_before']:.2f} lat {x['latent_cost_share_one_step_before']:.2f} perfect {x['perfect_step_count_share']:.3f}" for k, x in v.items() if k.startswith("flat")))
json.dump(dict(results=res, heads=heads), open("/scratch/js16012/tmp/bypass/llqrl/llqrl_table.json", "w"), indent=1)
