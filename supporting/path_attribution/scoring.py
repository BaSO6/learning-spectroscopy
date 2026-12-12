from itertools import product
import argparse
from core import *
FEATURES=('multi','last','nuisance','frequency')
NAMES=('prompt_MI','within_prompt_TC','signed_Y')
def directory(stage,h):return ROOT/stage/h
def collect(stage,truth=False):
    rows=[]
    for h in HOSTS:
        p=directory(stage,h);reg=load(p/'registry.json')
        key=load(p/'private/key.json') if truth else {}
        for r in reg:
            item=dict(**r,host=h,obs=load(p/'public'/(r['id']+'.json')))
            if truth:item.update(key[r['id']])
            rows.append(item)
    return rows
def feature(obs,k):
    z=np.array(obs['struct'])
    if k=='multi':return z.flatten()
    if k=='last':return z[-1]
    if k=='nuisance':return np.array([obs['y'][-1],obs['acc'][-1]])
    return np.array(obs['freq'][-1]).flatten()
def fit(rows,condition="intact"):
    fs={}
    for arch in ARCH:
        fs[arch]={}
        g=[r for r in rows if r['arch']==arch and r['condition']==condition]
        for k in FEATURES:
            vals=np.stack([feature(r['obs'],k) for r in g]);floor=(np.array([.01,.005]) if k=='nuisance' else .001 if k=='frequency' else .01)
            scale=np.maximum(vals.std(0),floor);center=np.stack([np.mean([feature(r['obs'],k) for r in g if r['route']==route],0) for route in PATHS])
            fs[arch][k]=dict(scale=scale.tolist(),centers=center.tolist())
    return fs
def predict(rules,arch,obs):
    out={}
    for k in FEATURES:
        v=feature(obs,k);rule=rules[arch][k];d=(((v-np.array(rule['centers']))/rule['scale'])**2).sum(1)
        out[k]=int(np.argmin(d)) if abs(d[0]-d[1])>1e-12 else -1
    return out
def ymeas(r):
    o=r['obs'];return np.array([*o['struct'][-1],(2*r['sign']-1)*o['y'][-1]])
def deltas(rows):
    inp={(r['seed'],r['arch'],r['route'],r['sign'],r['condition']):ymeas(r) for r in rows}
    seeds=sorted({r['seed'] for r in rows});out={}
    for arch,cond in product(ARCH,CONDS[1:]):
        a=np.array([[[inp[seed,arch,route,s,cond]-inp[seed,arch,route,s,'intact'] for s in [0,1]] for route in PATHS] for seed in seeds])
        out[arch,cond]=a.mean(2) # seeds, routes, metrics
    return out
def seal():
    folder=ROOT/'forecast';folder.mkdir(exist_ok=True)
    if (folder/'seal.json').exists():raise FileExistsError('forecast already sealed')
    rows=collect('dev',True);assert len(rows)==256
    write(folder/'rules.json',fit(rows));write(folder/'condition_rules.json',{c:fit(rows,c) for c in CONDS});delta=deltas(rows);pred={};choices=[]
    for (arch,cond),a in delta.items():
        pred[arch+'_'+cond]=a.mean(0).tolist()
        if arch=='loop' and cond!='both':
            d=a[:,1]-a[:,0];scores=abs(d.mean(0))/np.maximum(d.std(0,ddof=1),.01)
            choices.extend((float(v),cond,j) for j,v in enumerate(scores))
    _,cond,j=max(choices,key=lambda a:a[0])
    write(folder/'interventions.json',dict(route_order=list(PATHS),metrics=list(NAMES),changes=pred,focus=dict(arch='loop',condition=cond,metric=j)))
    files=['core.py','train.py','scoring.py','evaluate.py','control.py','audit.py','lib/experiment.py','lib/hmodel.py','lib/tasks.py','design.txt','scoring.txt','forecast/rules.json','forecast/condition_rules.json','forecast/interventions.json','banks/match.json','banks/dev.json','banks/test.json','banks/dev.npy','banks/test.npy']
    write(folder/'seal.json',dict(utc=now(),files={f:sha(ROOT/f) for f in files}))
    print('Sealed before confirmation',cond,NAMES[j],pred['loop_'+cond])
def freeze_test():
    p=ROOT/'decisions';p.mkdir(exist_ok=True)
    if (p/'seal.json').exists():raise FileExistsError(p/'seal.json')
    seal=load(ROOT/'forecast/seal.json');assert all(sha(ROOT/f)==digest for f,digest in seal['files'].items())
    rules=load(ROOT/'forecast/rules.json');rows=collect('test')
    assert len(rows)==512 and len({r['id'] for r in rows})==512
    out={r['id']:predict(rules,r['arch'],r['obs']) for r in rows}
    conditional=load(ROOT/'forecast/condition_rules.json')
    by_condition={r['id']:predict(conditional[r['condition']],r['arch'],r['obs']) for r in rows}
    write(p/'known_edit.json',by_condition)
    write(p/'anonymous.json',out);write(p/'seal.json',dict(utc=now(),predictions=sha(p/'anonymous.json'),known_edit=sha(p/'known_edit.json'),development=sha(ROOT/'forecast/seal.json')))
    print('Frozen decisions',len(out))
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('step',choices=['seal','predict']);v=ap.parse_args()
    (seal if v.step=='seal' else freeze_test)()
