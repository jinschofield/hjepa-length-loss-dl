import collections
T='/scratch/js16012/hjepa_home/results'; B='/scratch/js16012/burst_results'
d={}
for l in open('rel.tsv'):
    run,ev,vals=l.rstrip('\n').split('\t')
    for tok in vals.split():
        k,v=tok.split('='); d[(run,ev,k[0],k[1:])]=v
def cell(run,ev,root=None):
    for r in ([root] if root else ['T','B']):
        v=[d.get((run,ev,r,p)) for p in ('p42','p43','p44')]
        if all(x not in (None,'NA') for x in v):
            f=[float(x) for x in v]
            return "%.1f (%s) `%s/%s/%s`"%(sum(f)/3,'/'.join('%g'%x for x in f),'T' if r=='T' else 'B',run,ev)
    return None
def multi(pre,m,ev,sfx=''):
    out=[]
    for ts in ('','_ts43','_ts44'):
        c=cell(f'{pre}{m}{sfx}{ts}_fd2',ev)
        out.append((ts or '_ts42')[3:]+': '+(c.split(' `')[0] if c else 'missing'))
    return '; '.join(out[1:])
M={'plain':'l2o_fixed2','length':'l2o_rand_uni','residual':'l2o_fact_fixed2_resid','both':'l2o_fact_uni_resid'}
envs=[('AntMaze normal','','ant_l2_seg'),('AntMaze far 5 cells','','ant_l2_seg_d5'),('AntMaze 6 cells','','ant_l2_seg_c6_burst'),('AntMaze 7 cells','','ant_l2_seg_d7'),
('FourRoom normal','fourroom_','fourroom_l2_seg'),('FourRoom far 3 doors','fourroom_','cpu_c3'),('Push-T','pusht_','pusht_l2_seg'),('Cube','cube_','cube_l2_seg'),
('Scene (20-step goals)','scene_','scene_l2_seg'),('Scene (80-step goals)','scene_','scene_l2_seg_o80'),('Reacher normal o50','reacher_','reacher_l2_seg_o50'),('Reacher hard o50','reacher_','reacher_l2_seg_hard_o50')]
L=[]
L.append('### A. The four H-JEPA variants (no learned distance)\n')
L.append('| environment | method | seed 42: mean (planner 42/43/44) and path | other training seeds (mean) |\n|---|---|---|---|')
for name,pre,ev in envs:
    for mn,m in M.items():
        c=cell(pre+m+'_fd2',ev) or 'missing'
        o=multi(pre,m,ev) if pre in('','fourroom_','pusht_','cube_') else 'none trained'
        if ev=='cpu_c3': o=multi(pre,m,'far_c3')
        L.append(f'| {name} | {mn} | {c} | {o} |')
L.append('\n### B. Learned distances (training seed 42)\n')
L.append('| environment | row | mean (planner 42/43/44) and path |\n|---|---|---|')
rows=[('plain + CRL','l2o_fixed2','_dc_crl'),('plain + QRL','l2o_fixed2','_dc_qrl'),('plain + HILP','l2o_fixed2','_dc_hilp'),('plain + T2G','l2o_fixed2','_dc_t2g'),('plain + podreg','l2o_fixed2','_dc_podreg'),('plain + in-model (td1)','l2o_fixed2_td1',''),('both + QRL','l2o_fact_uni_resid','_dc_qrl'),('both + T2G','l2o_fact_uni_resid','_dc_t2g')]
envs2=[('AntMaze normal','','ant_l2_seg'),('AntMaze far 5 cells','','ant_l2_seg_d5'),('AntMaze 6 cells','','ant_l2_seg_c6'),('AntMaze 7 cells','','ant_l2_seg_d7'),('FourRoom normal','fourroom_','fourroom_l2_seg'),('FourRoom far 3 doors','fourroom_','far_c3'),('Push-T','pusht_','pusht_l2_seg'),('Cube','cube_','cube_l2_seg'),('Scene','scene_','scene_l2_seg'),('Reacher','reacher_','reacher_l2_seg_o50')]
for name,pre,ev in envs2:
    for rn,m,tag in rows:
        c=cell(pre+m+'_fd2',ev+tag) or 'MISSING'
        L.append(f'| {name} | {rn} | {c} |')
open('auto_tables.md','w').write('\n'.join(L)+'\n'); print('\n'.join(L))
