import json,hashlib
from pathlib import Path
from collections import Counter
import numpy as np
from design import HERE,T_MAP,V_MAP,ARMS,SEEDS
Q=json.loads((HERE/'design.json').read_text())['held']
F=np.array([x['family'] for x in Q]); batches=np.array([x['block'] for x in Q])
def dump(n,obj):(HERE/n).write_text(json.dumps(obj,indent=2,allow_nan=False))
def margins(joint): # q, template, depth, TV-bit joint states (T-major)
    z=joint.reshape(*joint.shape[:-1],2,2)
    t=np.logaddexp.reduce(z,axis=-1);v=np.logaddexp.reduce(z,axis=-2)
    signs=np.array([(2*T_MAP[q['color']]-1,2*V_MAP[q['station']]-1) for q in Q])
    return np.stack((t[...,1]-t[...,0],v[...,1]-v[...,0]),-1)*signs[:,None,None,:]
def bounds(low,high):
    lo=low.reshape(*low.shape[:-1],2,2);hi=high.reshape(*high.shape[:-1],2,2)
    out=[]
    for axis,bit in ((-1,[T_MAP[q['color']] for q in Q]),(-2,[V_MAP[q['station']] for q in Q])):
        a=np.logaddexp.reduce(lo,axis=axis);b=np.logaddexp.reduce(hi,axis=axis)
        bit=np.asarray(bit)[:,None,None,None]
        get=lambda x,ix:np.take_along_axis(x,ix,-1)[...,0]
        out.append(np.stack((get(a,bit)-get(b,1-bit),get(b,bit)-get(a,1-bit)),-1))
    return np.stack(out,-2)
def read(name):
    with np.load(HERE/'observations'/(name+'.npz')) as f: fields=f['fields'].astype(float)
    assert fields.shape==(256,2,4,4,4,5)
    exact=fields[...,0].sum(-1);vis=fields[...,2].min(-1)>0
    lo=np.where(vis,exact,-np.inf);upper=fields[...,3]
    # Allow 2e-6 in the residual from FP32 summation. Keep visible probabilities exact.
    upper=np.where(fields[...,2]>0,fields[...,0],np.minimum(0,np.logaddexp(upper,np.log(2e-6))))
    hi=upper.sum(-1)
    inter=bounds(lo,hi);m=margins(exact); assert ((m>=inter[...,0]-1e-4)&(m<=inter[...,1]+1e-4)).all()
    fc=json.loads((HERE/'observations'/(name+'_free.json')).read_text())
    counts=[[dict(Counter(v['category'] for v in fc if v['r']==d and (fam==2 or Q[v['q']]['family']==fam)))
             for d in (1,2,3,4)] for fam in (0,1,2)]
    return dict(m=m,mhot=margins(fields[...,1].sum(-1)),interval=inter,
                mass=np.exp(np.logaddexp.reduce(exact,axis=-1)),entropy=fields[...,0,0,4], free=counts)
def collect(hold=False):
    base=read('base');rows={};allscore={}
    for seed in (SEEDS if hold else SEEDS[:2]):
        for arm in ARMS:
            name=f'{seed}_{arm}';v=read(name)
            s=v['m']-base['m']; hot=v['mhot']-base['mhot']
            lb=v['interval'][...,0]-base['interval'][...,1];ub=v['interval'][...,1]-base['interval'][...,0]
            assert np.all((lb<=s+1e-4)&(ub>=s-1e-4))
            width=ub-lb;both=np.isfinite(width).all(axis=1)
            def family_mean(a):return np.stack([a[F==k].mean((0,1)) for k in (0,1)])
            rows[name]=dict(family=family_mean(s).tolist(),temp2=family_mean(hot).tolist(),
                        correct_event_mass=family_mean(v['mass']).tolist(),entropy=family_mean(v['entropy']).tolist(),
                        finite_top5_bounds=both.mean(0).tolist(),
                        top5_sign_fraction=(((lb>0).all(1)|(ub<0).all(1)).mean(0)).tolist(),
                        batch=np.stack([s[batches==b].mean((0,1)) for b in range(4)]).tolist(),
                        order_disagreement=np.abs(s[:,0]-s[:,1]).mean(0).tolist(), free=v['free'])
            allscore[name]=s
    return rows,base
def train_rule(rows):
    v={a:np.array([rows[f'{s}_{a}']['family'][0] for s in SEEDS[:2]]) for a in ('A','B')}
    means=np.stack([v[a].mean(0) for a in ('A','B')]); delta=means[0]-means[1]
    denom=sum(v[a].var(0,ddof=1).sum(-1) for a in v)+.05
    score=(delta**2).sum(-1)/denom
    radius=np.maximum(.30,2*np.max([np.linalg.norm(v[a]-means[i],axis=-1).max(0) for i,a in enumerate(v)],0))
    return dict(J=score.tolist(),depth=int(score.argmax())+1,means=means.tolist(),radius=radius.tolist())
def held_decision(rows,rule):
    means=np.asarray(rule['means']);rad=rule['radius'];acts={}
    for r in range(4):
        acts[r+1]={}
        for arm in ARMS:
            v=np.array(rows[f'{SEEDS[-1]}_{arm}']['family'][1][r]);d=np.linalg.norm(means[:,r]-v,axis=-1)
            i=d.argmin();dec='AB'[i] if abs(d[1]-d[0])>=.15 and d[i]<=rad[r] else 'reject'
            acts[r+1][arm]=dict(label=dec,dist=d.tolist())
    return acts
def main(cmd):
    if cmd=='freeze':
        rows,_=collect();r=train_rule(rows);dump('depth_rule.json',r)
        (HERE/'depth_rule.sha256').write_text(hashlib.sha256((HERE/'depth_rule.json').read_bytes()).hexdigest())
        return
    assert hashlib.sha256((HERE/'depth_rule.json').read_bytes()).hexdigest()==(HERE/'depth_rule.sha256').read_text()
    rows,base=collect(True);rule=json.loads((HERE/'depth_rule.json').read_text())
    assert rule==train_rule(rows)
    diff={}
    for seed in SEEDS:
        x={a:np.array(rows[f'{seed}_{a}']['family']) for a in ARMS}
        diff[seed]=np.stack(((x['A']-x['B'])[:,:,0],(x['B']-x['B0'])[:,:,1]),-1).tolist()
    dump('scores.json',dict(rule=rule,checkpoints=rows,contrasts=diff,decisions=held_decision(rows,rule),
          base_free=base['free'],base_mass=np.stack([base['mass'][F==k].mean((0,1)) for k in (0,1)]).tolist(),
          base_preference=np.stack([base['m'][F==k].mean((0,1)) for k in (0,1)]).tolist()))
if __name__=='__main__':
    import sys
    main(sys.argv[1])
