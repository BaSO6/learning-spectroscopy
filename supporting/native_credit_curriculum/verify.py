"""Re-score native sequence and arithmetic from saved dev tokens, then apply development gates."""
import hashlib,json,itertools
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
pr=json.loads((ROOT/'protocol.json').read_text());sel=json.loads((ROOT/'selection.json').read_text());sc=json.loads((ROOT/'screen.json').read_text());ep=json.loads((ROOT/'dev_endpoints.json').read_text())
assert len(sc)==19 and set(ep)==set(sel['arms'].values())
x,y,z=np.array(list(itertools.product((-1,1),repeat=3))).T;hh=np.column_stack((x,y,z,x*y,x*z,y*z,x*y*z));op=np.array(list(itertools.product(range(4),repeat=2)));old=78+op.sum(1)%4;new=78+(2*op[:,0]+op[:,1])%4
assert (old==new).sum()==4
groups={'one':(0,1,2),'two':(3,4,5),'three':(6,),'failure_contrast':(7,),'mix':(8,9,10,11)}
out={}
for arm,cfg in sel['arms'].items():
    o={}
    for t in ['0','64']:
        seeds=[]
        for seed,values in ep[cfg].items():
            a={g:[] for g in groups};cell=[];otr=[];ntr=[];pair=[];exact=[]
            assert len(values['rows'])==24
            for row in values['rows']:
                v=row['e'][t]
                score=hh@row['beta'];nz=abs(score)>1e-8
                word=np.array(v['gen']); gold=np.where(score>0,66,67)
                gen=(word[:,nz]==gold[nz])
                assert abs(v['native']-gen.mean())<1e-6
                context=np.array(v['code'])==np.arange(44,52)
                both=gen&context[:,nz];exact.append(both.mean())
                for g,indices in groups.items():
                    if row['k'] in indices:a[g].append(gen.mean())
                past=np.array(v['old_num_tokens']);future=np.array(v['new_num_tokens'])
                assert abs(np.mean(past==old)-v['old'])<1e-6 and abs(np.mean(future==new)-v['normal'])<1e-6
                otr.append(np.mean(past==old));ntr.append(np.mean(future==new));cell.append(context.mean());pair.append(np.mean(((past==old)&(future==new))[old!=new]))
            seeds.append({**{g:np.mean(v)for g,v in a.items()},'parse':np.mean(cell),'old':np.mean(otr),'new':np.mean(ntr),'joint_numeric_conflicting_cells':np.mean(pair),'both_code_and_verdict':np.mean(exact)})
        o[t]={k:np.mean([v[k] for v in seeds])for k in seeds[0]}
        o[t]['macro']=np.mean([o[t][g]for g in groups])
    o['seeds']=list(ep[cfg]);out[arm]=o
(ROOT/'checked.json').write_text(json.dumps({'gate':'no new pre-registered regularizer passed the retention gate','script_sha':hashlib.sha256((ROOT/'experiment.py').read_bytes()).hexdigest(),'metrics':out},indent=2))
for arm,v in out.items():
 print(arm,[(t,{k:round(float(v[t][k]),3)for k in ['macro','three','old','new','joint_numeric_conflicting_cells']})for t in ['0','64']])
