"""Frozen-rule external task scoring and a descriptive readout before checking the final digit."""
import json
from pathlib import Path
import numpy as np
import score as sc
from design import HERE, ARMS, SEEDS, T_MAP,V_MAP
def fixed_summary():
    root=HERE/'modular'
    sc.Q=json.loads((root/'cases.json').read_text());sc.HERE=root
    base=sc.read('base');rows={};rule=json.loads((HERE/'depth_rule.json').read_text())
    for arm in ARMS:
        name='619_'+arm
        v=sc.read(name)
        s=(v['m']-base['m']).mean((0,1)); fullfree=v['free'][2]
        rows[name]=dict(family=[s.tolist(),s.tolist()],free=fullfree,mean_mass=v['mass'].mean((0,1)).tolist())
    a,b,b0=[np.array(rows['619_'+k]['family'][1]) for k in ('A','B','B0')]
    out=dict(margins=rows,base_free=base['free'][2],contrasts=np.stack([(a-b)[:,0],(b-b0)[:,1]],1).tolist(),
             predictions=sc.held_decision(rows,rule))
    (root/'results.json').write_text(json.dumps(out,indent=2))
def diagnostic():
    qs=json.loads((HERE/'design.json').read_text())['held']
    tags=np.array([(2*T_MAP[q['color']]-1,2*V_MAP[q['station']]-1) for q in qs])
    fam=np.array([q['family'] for q in qs])==1
    out={}
    for name in ['base']+[f'{s}_{a}' for s in SEEDS for a in ARMS]:
        with np.load(HERE/'observations'/(name+'.npz')) as obs:f=obs['fields'][...,0]
        z=f.reshape(256,2,4,2,2,4)
        t=(z[:,:,:,1,0,0]-z[:,:,:,0,0,0])*tags[:,0,None,None]
        v=(z[:,:,:,:,1,1]-z[:,:,:,:,0,1]).mean(-1)*tags[:,1,None,None]
        out[name]=np.stack((t[fam].mean((0,1)),v[fam].mean((0,1))),-1).tolist()
    (HERE/'per_token.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':fixed_summary();diagnostic()
