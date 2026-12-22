"""Dec 17: write queue.txt (priority order) for the feeder. Line: name|needs|done|env assignments|script.  Light; login-node safe."""
import sys; sys.path.insert(0, "/scratch/js16012/tmp/bypass/stitchpos")
from cells import *
Q = []
def train(name, units, heads, need=""): Q.append(f"{name}|{units} {need}|{' '.join(heads)}|UNITS={D}/{units}|sp_multi.sbatch")
def ev(name, model, env, cfg, tagb, ovr, head, outk, seeds="42 43 44", extra=""):
    done = " ".join(f"{rdir(model, tagb, outk)}/p{s}/metrics.yaml" for s in seeds.split())
    Q.append(f"{name}|{head}|{done}|MODEL={model} ENVN={env} EVALCFG={cfg} TAGB={tagb} HEAD={head} OUTK={outk} PSEEDS='{seeds}' OVR='{ovr}' {extra}|sp_eval1.sbatch")
def cell(key, short, which=("F", "c")):
    env, pre, cfg, tagb, ovr, _, one = CELLS[key]
    for w in which:
        model = pre + (FULLM if w == "F" else PLAINM)
        for seeds in (["42", "43", "44"] if one else ["42 43 44"]): ev(f"sp_ev_{short}_{w}{seeds.replace(' ', '') if one else ''}", model, env, cfg, tagb, ovr, head_of(model), "sp_exp_q50", seeds)
A = "/scratch/js16012/hjepa_home/distheads/ant/s42"
# 1. AntMaze on our models
train("sp_tr_ant", "units_ant.txt", [head_of(m, n) for m in ("l2o_fact_uni_resid", "l2o_rand_uni") for n in ("sp_exp_q50", "podexp")])
for tag, cfg in (("d5", "ant_l2_seg_d5"), ("n", "ant_l2_seg")):
    ev(f"sp_ev_ant{tag}_F", "l2o_fact_uni_resid", "ant", cfg, cfg, "", head_of("l2o_fact_uni_resid"), "sp_exp_q50")
for tag, cfg in (("d5", "ant_l2_seg_d5"), ("n", "ant_l2_seg")):
    ev(f"sp_ev_ant{tag}_Fpodexp", "l2o_fact_uni_resid", "ant", cfg, cfg, "", head_of("l2o_fact_uni_resid", "podexp"), "podexp")
    ev(f"sp_ev_ant{tag}_L", "l2o_rand_uni", "ant", cfg, cfg, "", head_of("l2o_rand_uni"), "sp_exp_q50"); ev(f"sp_ev_ant{tag}_Lpodexp", "l2o_rand_uni", "ant", cfg, cfg, "", head_of("l2o_rand_uni", "podexp"), "podexp")
ev("sp_ev_antd5_plainqrl", "l2o_fixed2", "ant", "ant_l2_seg_d5", "ant_l2_seg_d5", "", A + "/qrl/head.pt", "qrl", extra="KIND=qrl")   # (d) at 5 cells on Torch: the Torch QRL head of the 85.3 normal-goal row
# 2. neighbour-source controls (plain model)
for tag, cfg in (("d5", "ant_l2_seg_d5"), ("n", "ant_l2_seg")):
    for v in ("l1", "rand", "pix"): ev(f"sp_ev_ant{tag}_nb{v}", "l2o_fixed2", "ant", cfg, cfg, "", f"{A}/sp_exp_q50_{v}/head.pt", f"sp_exp_q50_{v}")
# 3. Cube + Push-T
train("sp_tr_cp", "units_cp.txt", need="smoke/multi/OK", heads=[head_of(e + m) for e in ("cube_", "pusht_") for m in (FULLM, PLAINM)])
cell("Cube", "cube"); cell("Push-T", "pusht")
T2G = "LIBP=/scratch/js16012/baselines/distance_t2g/heads.py KIND=qrl POW=2 ONLY=0"
ev("sp_ev_cube_Fqrl", "cube_l2o_fact_uni_resid", "cube", "cube_l2_seg", "cube_l2_seg", "", H + "/distheads_t2g/cube_l2o_fact_uni_resid/qrl/head.pt", "qrl", extra=T2G)
# 4. FourRoom far, then Scene, then FourRoom normal
train("sp_tr_sf", "units_sf.txt", need="smoke/multi/OK", heads=[head_of(e + m) for e in ("scene_", "fourroom_") for m in (FULLM, PLAINM)])
cell("FourRoom far (3 doors)", "frfar")
for k, s in (("Scene 20", "sc20"), ("Scene 80", "sc80"), ("Scene 160", "sc160"), ("Scene 240", "sc240")): cell(k, s)
cell("FourRoom normal", "frn")
O = S + "/droid_l2o_fact_uni_resid_idm"; Q.append(f"sp_droid_F|{O}/cache/train.pt {O}/cache/val.pt|{O}/heads/DONE||sp_droid.sbatch")   # DROID FULL-model heads + ranking
# 5. AntMaze 6 / 7 cells
cell("AntMaze 6 cells", "antc6"); cell("AntMaze 7 cells", "antd7")
open(D + "/queue.txt", "w").write("\n".join(Q) + "\n"); print(len(Q), "entries")
# 6. lowest priority: R1 / R2 regulariser heads (plain model). Gated by state/R_OK so they never take a slot before the FULL cells.
QR = []
for tag, cfg in (("d5", "ant_l2_seg_d5"), ("n", "ant_l2_seg")):
    for v in ("sp_sig_w1", "sp_sig_w10", "sp_vic", "podvic"):
        done = " ".join(f"{rdir('l2o_fixed2', cfg, v)}/p{s}/metrics.yaml" for s in (42, 43, 44))
        QR.append(f"sp_ev_ant{tag}_R{v}|{A}/{v}/head.pt {D}/state/R_OK|{done}|MODEL=l2o_fixed2 ENVN=ant EVALCFG={cfg} TAGB={cfg} HEAD={A}/{v}/head.pt OUTK={v} PSEEDS='42 43 44' OVR='' |sp_eval1.sbatch")
open(D + "/queue.txt", "a").write("\n".join(QR) + "\n"); print(len(QR), "R entries")
