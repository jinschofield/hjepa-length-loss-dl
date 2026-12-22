"""Dec 13: results table for the positive-only heads vs references, plus head diagnostics. Light (yaml/json only); login-node safe."""
import json, os, re
H = "/scratch/js16012/hjepa_home"; R = H + "/results"
REF = {"ant": {"plain": 42.0, "LL": 51.3, "QRL(Bursting)": 82.7}, "antd5": {"plain": 8.7, "LL": 4.7, "QRL(Bursting)": 68.7},
       "fr": {"plain": 67.3, "LL": 98.0, "QRL(Bursting)": 100.0}, "frfar": {"plain": 1.3, "LL": 0.7, "QRL(Bursting)": 45.3}}
CELLS = {"ant": ("l2o_fixed2_fd2", "ant_l2_seg"), "antd5": ("l2o_fixed2_fd2", "ant_l2_seg_d5"),
         "fr": ("fourroom_l2o_fixed2_fd2", "fourroom_l2_seg"), "frfar": ("fourroom_l2o_fixed2_fd2", "far_c3")}
THR = {"ant": 77.7, "fr": 95.0, "antd5": 58.7, "frfar": 35.3}


def sr(path):
    try:
        for l in open(path):
            m = re.match(r"success_rate:\s*([0-9.eE+-]+)", l)
            if m: v = float(m.group(1)); return v * 100 if v <= 1 else v
    except FileNotFoundError: return None


out = {}
for c, (twin, tag) in CELLS.items():
    for k in ("podreg", "podsig", "qrl"):
        rs = [sr(f"{R}/{twin}/{tag}_dc_{k}/p{s}/metrics.yaml") for s in (42, 43, 44)]
        if all(r is None for r in rs): continue
        done = [r for r in rs if r is not None]; m = sum(done) / len(done)
        ref = REF[c]; f = (m - ref["plain"]) / (ref["QRL(Bursting)"] - ref["plain"])
        out[f"{c}:{k}"] = dict(per_seed=rs, mean=round(m, 1), gain_share=round(f, 2), meets=m >= THR[c], n_seeds=len(done))
        print(f"{c:6s} {k:7s} {'/'.join('-' if r is None else f'{r:.0f}' for r in rs)} = {m:.1f} | share {f:.2f} | thr {THR[c]} {'MEETS' if m >= THR[c] else 'no'} | refs {ref}")
diag = {}
for e in ("ant", "fourroom"):
    for k in ("podreg", "podsig", "qrl"):
        p = f"{H}/distheads/{e}/s42/{k}/head.pt.json"
        if not os.path.exists(p): continue
        j = json.load(open(p)); v = j["val"]
        diag[f"{e}:{k}"] = dict(spearman_head=round(v["spearman_head_vs_steps"], 3), spearman_latent=round(v["spearman_latent_vs_steps"], 3),
                                flat_N8=v.get("flat_N8", {}).get("head_cost_share_one_step_before"), d_by_k=v["head_dist_by_steps"],
                                steps=j["steps_done"], train_min=round(j["train_seconds"] / 60, 1), gpu=j["gpu"])
        print(f"DIAG {e:8s} {k:7s}", json.dumps(diag[f"{e}:{k}"]))
json.dump({"results": out, "diag": diag}, open("/scratch/js16012/tmp/bypass/podist/podist_dec13.json", "w"), indent=1)
