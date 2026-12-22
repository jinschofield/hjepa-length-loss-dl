#!/usr/bin/env python3
"""Dec 16: table of the cells filled by the bm16 jobs (reads metrics.yaml / chunk files only; safe on the login node)."""
import glob, json, os, re
T = "/scratch/js16012/hjepa_home/results/"
def cell(run, ev, seeds=(42, 43, 44)):
    v = []
    for s in seeds:
        d = f"{T}{run}/{ev}/p{s}"; m = d + "/metrics.yaml"
        if os.path.exists(m):
            v.append(float(re.search(r"^success_rate:\s*([0-9.eE+-]+)", open(m).read(), re.M).group(1)))
        else:
            cs = glob.glob(d + "/chunks/*.json"); ok = sum(sum(json.load(open(c))["episode_successes"]) for c in cs)
            v.append(f"[{ok}/{len(cs)} tasks]")
    done = all(isinstance(x, float) for x in v)
    return (f"{sum(v) / len(v):.1f} ({'/'.join(f'{x:.0f}' for x in v)})" if done else "INCOMPLETE " + " ".join(f"{x:.0f}" if isinstance(x, float) else x for x in v)) + f" `T/{run}/{ev}`"
def rows(title, items):
    print(f"\n### {title}\n\n| environment | row | mean (planner 42/43/44) and path |\n|---|---|---|")
    for env, row, run, ev in items: print(f"| {env} | {row} | {cell(run, ev)} |")
P, Bo = "l2o_fixed2_fd2", "l2o_fact_uni_resid_fd2"
rows("Tier 1", [("AntMaze far 5 cells", "plain + T2G", P, "ant_l2_seg_d5_dc_t2g"), ("AntMaze far 5 cells", "both + T2G", Bo, "ant_l2_seg_d5_dc_t2g"),
    ("FourRoom normal", "residual (four-variant row)", "fourroom_l2o_fact_fixed2_resid_fd2", "fourroom_l2_seg"),
    ("FourRoom normal", "plain + T2G", "fourroom_" + P, "fourroom_l2_seg_dc_t2g"), ("FourRoom normal", "plain + podreg", "fourroom_" + P, "fourroom_l2_seg_dc_podreg"),
    ("FourRoom normal", "plain + in-model (td1)", "fourroom_l2o_fixed2_td1_fd2", "fourroom_l2_seg"), ("FourRoom normal", "both + QRL", "fourroom_" + Bo, "fourroom_l2_seg_dc_qrl"),
    ("FourRoom normal", "both + T2G", "fourroom_" + Bo, "fourroom_l2_seg_dc_t2g"),
    ("FourRoom far 3 doors", "plain + T2G", "fourroom_" + P, "far_c3_dc_t2g"), ("FourRoom far 3 doors", "plain + podreg", "fourroom_" + P, "far_c3_dc_podreg"),
    ("FourRoom far 3 doors", "plain + in-model (td1)", "fourroom_l2o_fixed2_td1_fd2", "gpu_c3"), ("FourRoom far 3 doors", "both + QRL", "fourroom_" + Bo, "far_c3_dc_qrl"),
    ("FourRoom far 3 doors", "both + T2G", "fourroom_" + Bo, "far_c3_dc_t2g")])
rows("Tier 2", [(n, f"plain + {lab}", f"{e}_l2o_fixed2{'_td1' if k == 'td1' else ''}_fd2", f"{e}_l2_seg" + ("" if k == "td1" else f"_dc_{k}"))
    for e, n in (("pusht", "Push-T"), ("cube", "Cube")) for k, lab in (("crl", "CRL"), ("hilp", "HILP"), ("podreg", "podreg"), ("td1", "in-model (td1)"))])
for ev, n in (("scene_l2_seg", "Scene (20-step goals)"), ("scene_l2_seg_o80", "Scene (80-step goals)")):
    it = [(n, lab, f"scene_l2o_{a}_fd2", ev) for a, lab in (("fixed2", "plain"), ("rand_uni", "length"), ("fact_fixed2_resid", "residual"), ("fact_uni_resid", "both"))]
    it += [(n, f"plain + {k.upper() if k != 'podreg' else k}", "scene_l2o_fixed2_fd2", f"{ev}_dc_{k}") for k in ("crl", "qrl", "hilp", "t2g", "podreg")]
    it += [(n, "plain + in-model (td1)", "scene_l2o_fixed2_td1_fd2", ev), (n, "both + QRL", "scene_l2o_fact_uni_resid_fd2", f"{ev}_dc_qrl"), (n, "both + T2G", "scene_l2o_fact_uni_resid_fd2", f"{ev}_dc_t2g")]
    rows("Tier 3: " + n, it)
rows("Both + QRL cells moved from the low-priority account", [("AntMaze normal", "both + QRL", Bo, "ant_l2_seg_dc_qrl"), ("AntMaze far 5 cells", "both + QRL", Bo, "ant_l2_seg_d5_dc_qrl"), ("Push-T", "both + QRL", "pusht_" + Bo, "pusht_l2_seg_dc_qrl")])
for off in (160, 240):
    ev, n = f"scene_l2_seg_o{off}", f"Scene ({off}-step goals)"
    it = [(n, lab, f"scene_l2o_{a}_fd2", ev) for a, lab in (("fixed2", "plain"), ("rand_uni", "length"), ("fact_fixed2_resid", "residual"), ("fact_uni_resid", "both"))]
    it += [(n, f"plain + {k.upper() if k != 'podreg' else k}", "scene_l2o_fixed2_fd2", f"{ev}_dc_{k}") for k in ("crl", "qrl", "hilp", "t2g", "podreg")]
    it += [(n, "both + QRL", "scene_l2o_fact_uni_resid_fd2", f"{ev}_dc_qrl"), (n, "both + T2G", "scene_l2o_fact_uni_resid_fd2", f"{ev}_dc_t2g")]
    rows("Scene long goals: " + n, it)
def first(run, evs):
    for e in evs:
        if glob.glob(f"{T}{run}/{e}/p4*"): return e
    return evs[0]
for c, n in (("c6", "AntMaze 6 cells"), ("d7", "AntMaze 7 cells")):
    ev = f"ant_l2_seg_{c}"; alt = lambda run, e: first(run, [e, e.replace(ev, ev + "_burst")])
    it = [(n, lab, f"l2o_{a}_fd2", alt(f"l2o_{a}_fd2", ev)) for a, lab in (("fixed2", "plain"), ("rand_uni", "length"), ("fact_fixed2_resid", "residual"), ("fact_uni_resid", "both"))]
    it += [(n, f"plain + {k.upper() if k != 'podreg' else k}", P, alt(P, f"{ev}_dc_{k}")) for k in ("crl", "qrl", "hilp", "t2g", "podreg")]
    it += [(n, "plain + in-model (td1)", "l2o_fixed2_td1_fd2", ev), (n, "both + QRL", Bo, alt(Bo, f"{ev}_dc_qrl")), (n, "both + T2G", Bo, f"{ev}_dc_t2g")]
    rows("AntMaze beyond 5 cells: " + n, it)
