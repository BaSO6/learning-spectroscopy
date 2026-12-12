"""Recompute native metrics directly from each recorded token ID and its hidden judge."""
from pathlib import Path
import numpy as np,json,itertools
D=Path(__file__).resolve().parent
bits=np.array(list(itertools.product((-1,1),repeat=3)))
H=np.stack([bits[:,s].prod(-1) for s in [(0,),(1,),(2,),(0,1),(0,2),(1,2),(0,1,2)]],1).astype(np.float32)
counts={};maxdiff=0.
for pref in ('scale3','cards','iso','adaptive'):
    count=0
    for f in D.glob(pref+'_test*.json'):
        d=json.loads(f.read_text())
        for v in d['groups'].values():
            rset=v if isinstance(v,list) else v['native']
            for r in rset:
                b=np.array(r['beta'],dtype=np.float32); f0=np.array(r['f'])
                truth=np.tile(H@b,len(f0)//8); use=abs(truth)>1e-7
                greedy=np.where(truth>0,71,73);g=np.array(r['greedy_tokens'])
                ds=max(abs(np.mean(greedy[use]==g[use])-r['greedy']),abs(np.mean((f0[use]>0)==(truth[use]>0))-r['acc']))
                maxdiff=max(maxdiff,ds); count+=1
    counts[pref]=count
assert maxdiff<5e-7,maxdiff
print(counts,'max_error',maxdiff)
(D/'token_check.json').write_text(json.dumps(dict(audit_rows=counts,max_error=maxdiff),indent=1))
