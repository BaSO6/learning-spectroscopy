"""Audit config hashes; aggregate at seed level including paired randomization and novel-task skill."""
import json,hashlib,numpy as np,itertools
from pathlib import Path
D=Path(__file__).resolve().parent
def signp(dif):
    d=np.array(dif)
    return np.mean([np.mean(d*np.array(s))>=np.mean(d)-1e-12 for s in itertools.product((-1,1),repeat=len(d))])
def check_groups(data,stage,kind):
    return {q:np.mean([el['greedy'] for el in rows if el['step']==stage and (kind=='all' or el['name'].startswith(kind))]) for q,rows in data.items()}
final={}
for c in ('scale3','cards','iso','adaptive','stress'):
    allseed=[]
    for fi in sorted(D.glob(c+'_test*.json' if c!='stress' else 'stress_new*.json')):
        d=json.loads(fi.read_text())
        if c=='stress':
            lock=D/'stress_frozen.json';assert hashlib.sha256(lock.read_bytes()).hexdigest()==d['config']
            who=json.loads((D/'iso_frozen.json').read_text())['which']
            rx={a:d['results'][who[a]] for a in 'CDE'}
            sd=int(fi.stem[len('stress_new'):])
            rows={a:[dict(name=r['name'],step=s,**r['snapshots'][i]) for r in rec for i,s in enumerate((0,64))] for a,rec in rx.items()}
            stages=(0,64)
        elif c=='adaptive':
            sd=int(fi.stem[len('adaptive_test'):]); lock=D/f'adaptive_freeze{sd}.json'
            assert d['config_sha']==hashlib.sha256(lock.read_bytes()).hexdigest()
            who=json.loads(lock.read_text())['selectors'];rows={a:d['groups'][n] for a,n in who.items()}; stages=(0,8,64)
        else:
            lock=D/(c+('_frozen.json' if c!='scale3' else '.json'))
            assert hashlib.sha256(lock.read_bytes()).hexdigest()==d['config']
            who=json.loads(lock.read_text())['which'];rows={a:d['groups'][n]['native'] for a,n in who.items()}
            sd=d['seed'];stages=(0,8,64)
        out={}
        for s in stages:
            out[s]={}
            for a,rec in rows.items():
                lev={}
                for sel in ('all','order1','order2','order3','legacy','novel'):
                    parts=[r for r in rec if r['step']==s and (sel=='all' or r['name'].startswith(sel))]
                    lev[sel]=float(np.mean([r['greedy'] for r in parts]))
                    if sel=='all':
                        for k in ('ordinary_new_accuracy','ordinary_new_nll','old_skill','ordinary','acc','nll'):
                            if k in parts[0]:lev[k]=float(np.mean([r[k] for r in parts]))
                out[s][a]=lev
        allseed.append(dict(seed=sd,result=out))
    if not allseed:continue
    ag={}
    for s,arms in allseed[0]['result'].items():
        ag[s]={a:{k:float(np.mean([d['result'][s][a][k] for d in allseed])) for k in m} for a,m in arms.items()}
    paired={}
    for s,arms in ag.items():
        paired[s]={}
        for a in arms:
            if a=='E':continue
            diff=[d['result'][s]['E']['all']-d['result'][s][a]['all'] for d in allseed]
            paired[s][a]=dict(mean=float(np.mean(diff)),oneway_exact_diagnostic=float(signp(diff)),positive=int(sum(v>1e-12 for v in diff)),ties=int(sum(abs(v)<1e-12 for v in diff)))
    final[c]=dict(n=len(allseed),seeds=allseed,means=ag,paired=paired)
(D/'review.json').write_text(json.dumps(final,indent=1))
for k,d in final.items():
    print(k,d['n'],'@64',[(a,round(m['all'],3)) for a,m in d['means'][64].items()])
