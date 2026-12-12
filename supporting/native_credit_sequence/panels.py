"""Data-only neutral facts on top of a generative category-name grammar."""
import copy
import hashlib
import sys
from pathlib import Path
import json
import numpy as np
import torch
from torch.nn import functional as F
import run
b=run.b
ROOT=Path(__file__).resolve().parent;OUT=ROOT/'panels'
H=run.H.numpy()
ORIG=b.batch
EXTRA=['fact_random0','fact_random1','fact_unrelated','fact_one','fact_ortho0','fact_ortho1','fact_ortho2','fact_ortho3']
for i,s in enumerate(EXTRA): b.CONFIGS[s]=s
def boards(name):
    idx=next(i for i,s in enumerate(EXTRA) if s==name)
    rng=np.random.default_rng(20250+idx)
    def random():
        tab=[]
        while len(tab)<16:
            rr=rng.choice([-1,1],8)
            if np.abs(rr.mean())==1 or np.max(np.abs(H.T@rr))>=8:continue
            tab.append(rr)
        return np.array(tab)
    a=random();d=a.copy()
    if name=='fact_unrelated':d=random()
    if name=='fact_one': a[::2]=a[0];a[1::2]=-a[0];d=a.copy()
    if name.startswith('fact_ortho'):
        basis=np.column_stack((np.ones(8),H))
        while True:
            g=basis[rng.permutation(8)].T
            if np.abs(g@H).max()<8:break
        a=np.row_stack((g,-g));d=a.copy()
    return np.array(a)>0,np.array(d)>0
BANK={s:boards(s) for s in EXTRA}
def batch(seed,cfg,n,common=False):
    if not isinstance(cfg,str):return ORIG(seed,cfg,n,common)
    tab=BANK[cfg];rng=np.random.default_rng(seed);ids=[];ys=[]
    for _ in range(n//4):
        cell=int(rng.integers(8));q=int(rng.integers(20,32));mode=int(rng.choice([b.TASK,b.AUDIT]));neutral=rng.random()<.35
        yes,no=([b.APPLY,b.SKIP] if mode==b.TASK else [b.HIGH,b.LOW])
        marker=int(rng.integers(16));bit=bool(tab[int(mode==b.AUDIT)][marker,cell])
        for j in range(4):
            w=b.words(mode,q,cell)
            if not neutral:w[-2]=89+marker
            ids.append(w);ys.append(yes if (j%2 if neutral else bit) else no)
    return torch.tensor(ids),torch.tensor(ys)
b.batch=batch
def skill(model):
    with torch.no_grad():
        seq,tar=b.ordinary(193353,256);return float((model(seq).argmax(-1)==tar).float().mean())
def dev():
    control=json.loads((ROOT/'frozen.json').read_text());rec=copy.deepcopy(control['data'])
    for name in EXTRA:
        ds=[];vals=[]
        for seed in (4681,4691,4703):
            m=run.train(seed,name,control['steps']);g=run.geometry(m);g['ordinary']=skill(m);ds.append(g)
            vals.extend(run.evaluate(m,seed,False,[0],control['eta']))
        rec[name]={'geometry':ds,'summary':{k:float(np.mean([d[k] for d in ds])) for k in ['cos','write','joint','bias','code','native','ordinary']},'performance':run.summarize(vals,0)}
        (OUT/'development.json').write_text(json.dumps(rec))
        print('DEV',name,rec[name]['summary'],rec[name]['performance'],flush=True)
    eligible=[k for k,v in rec.items() if v['summary']['code']>=.96 and v['summary']['native']>=.90]
    c=1/control['eta'];cost={}
    for name in eligible:
        cost[name]=float(np.mean([np.sum((np.array(v['T'])-c*np.eye(7))**2)+np.sum(np.array(v['intercept'])**2) for v in rec[name]['geometry']]))
    arms={'A':run.CAND[0],'B':run.CAND[1],'C':max(eligible,key=lambda k:rec[k]['summary']['cos']),'D':max(eligible,key=lambda k:rec[k]['summary']['write']),'E':min(eligible,key=cost.get)}
    spec=dict(arms=arms,cost=cost,eligible=eligible,seeds=[14923,14929,14939,14947,14951,14957,14969,14983],steps=control['steps'],eta=control['eta'],t=[0,64],test_problem_indices=[44,45,46,47],src=control['src'],core=control['core'],panels_hash=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),targets='Unchanged original eight-cell Walsh target, positive gain one log-odds unit after one update. Auxiliary panels exclude every exact +/- Walsh axis, including orthogonal panels. Common 64 steps learn new arithmetic; native full-vocab only and both polarities.')
    (OUT/'frozen.json').write_text(json.dumps(spec,indent=2));print('FROZEN',arms,flush=True)
def confirm():
    spec=json.loads((OUT/'frozen.json').read_text())
    assert spec['panels_hash']==hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    assert spec['src']==hashlib.sha256((ROOT/'run.py').read_bytes()).hexdigest()
    orig=run.composed
    def mapq(seq):
        z=orig(seq); ids=torch.where(seq[:,0]==b.AUDIT,seq[:,2],seq[:,0]); mask=(ids>=84)&(ids<88)
        if mask.any():
            n=ids[mask]-84+44
            z[mask,0]=20+n%7
            z[torch.arange(len(ids))[mask],torch.where(seq[mask,0]==b.AUDIT,3,1)]=32+(n%7+n//7)%7
        return z
    run.composed=mapq
    out={}
    for name in dict.fromkeys(spec['arms'].values()):
        out[name]={}
        for seed in spec['seeds']:
            m=run.train(seed,name,spec['steps']);vals=run.evaluate(m,seed,True,spec['t'],spec['eta'])
            out[name][seed]=vals;print('TEST',name,seed,*[run.summarize(vals,t) for t in spec['t']],flush=True)
        (OUT/'results.json').write_text(json.dumps(out,separators=(',',':')))
    import verify
    verify.ROOT=OUT
    if not (OUT/'run.py').exists():(OUT/'run.py').symlink_to('../run.py')
    verify.main()
if __name__=='__main__':
    if sys.argv[1]=='dev':dev()
    else:confirm()
