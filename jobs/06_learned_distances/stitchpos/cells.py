"""Dec 17: cell and method definitions shared by the queue generator and FULL_matrix.md."""
H = "/scratch/js16012/hjepa_home"; R = H + "/results"; S = H + "/distheads_sp"; D = "/scratch/js16012/tmp/bypass/stitchpos"
FAR = "load_eval_trajs_path=assets/eval_trajs/fourroom_far/fourroom_tp35_cross3_goal115_n50_d1.pt eval.goal_offset_steps=92 eval.eval_budget=322"
def scene_long(o): return f"load_eval_trajs_path=assets/eval_trajs/scene/goal_offset_{o}_val.pt eval.goal_offset_steps={o} eval.eval_budget={o * 3 // 2}"
# cell key -> (env, model prefix, eval config, tag base, overrides, no-head tag of the FULL model, one-seed-per-job)
CELLS = {
 "AntMaze normal": ("ant", "", "ant_l2_seg", "ant_l2_seg", "", None, False), "AntMaze 5 cells": ("ant", "", "ant_l2_seg_d5", "ant_l2_seg_d5", "", None, False),
 "Cube": ("cube", "cube_", "cube_l2_seg", "cube_l2_seg", "", None, False), "Push-T": ("pusht", "pusht_", "pusht_l2_seg", "pusht_l2_seg", "", None, False),
 "FourRoom far (3 doors)": ("fourroom", "fourroom_", "fourroom_l2_seg", "far_c3", FAR, "cpu_c3", True), "FourRoom normal": ("fourroom", "fourroom_", "fourroom_l2_seg", "fourroom_l2_seg", "", None, True),
 "Scene 20": ("scene", "scene_", "scene_l2_seg", "scene_l2_seg", "", None, False), "Scene 80": ("scene", "scene_", "scene_l2_seg_o80", "scene_l2_seg_o80", "", None, False),
 "Scene 160": ("scene", "scene_", "scene_l2_seg", "scene_l2_seg_o160", scene_long(160), None, False), "Scene 240": ("scene", "scene_", "scene_l2_seg", "scene_l2_seg_o240", scene_long(240), None, False),
 "AntMaze 6 cells": ("ant", "", "ant_l2_seg_c6", "ant_l2_seg_c6", "", None, False), "AntMaze 7 cells": ("ant", "", "ant_l2_seg_d7", "ant_l2_seg_d7", "", None, False)}
FULLM, PLAINM = "l2o_fact_uni_resid", "l2o_fixed2"
def head_of(model, name="sp_exp_q50"):
    return f"{H}/distheads/ant/s42/{name}/head.pt" if model == "l2o_fixed2" else f"{S}/{model}/{name}/head.pt"
def rdir(model, tagb, outk=None): return f"{R}/{model}_fd2/{tagb}" + (f"_dc_{outk}" if outk else "")
# methods per cell: label -> (model suffix, out kind or None, owner)
METHODS = [("FULL: both + sp_exp_q50", FULLM, "sp_exp_q50", "me"), ("(a) both, no head", FULLM, None, "existing/bm16"), ("(b) both + QRL", FULLM, "qrl", "bm16"),
           ("(c) plain + sp_exp_q50", PLAINM, "sp_exp_q50", "me"), ("(d) plain + QRL", PLAINM, "qrl", "bm16/existing"), ("plain, no head", PLAINM, None, "existing")]
