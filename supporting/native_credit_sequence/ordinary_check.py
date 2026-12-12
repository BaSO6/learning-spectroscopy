"""Audit the original math capability on a predetermined subset of the large replication.
Only the full=True scoring call changes. All 64 training minibatches remain the same.
"""
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn.attention import SDPBackend,sdpa_kernel
import replication as rep
r=rep.run
OUT=rep.OUT
spec=json.loads((OUT/'frozen.json').read_text())
old=r.b.continuation
def query(seed=0,n=32,full=False):
    if not full:return old(seed,n,full)
    aa,bb=np.array(list(__import__('itertools').product(range(4),repeat=2))).T
    return torch.tensor([[r.b.OTHER,32+int(i),36+int(j),6,7,6,7,52+int(i)] for i,j in zip(aa,bb)]),torch.tensor(78+(aa+bb)%4)
r.b.continuation=query
results={}
with sdpa_kernel([SDPBackend.MATH]):
    for seed in spec['seeds'][:4]:
        results[seed]={}
        for arm in ('B','C','D','E'):
            m=r.train(seed,spec['arms'][arm],spec['steps']);obs=rep.eval_many(m,seed,spec)
            vals={str(t):float(np.mean([row['e'][str(t)]['normal'] for row in obs])) for t in spec['t']}
            results[seed][arm]=vals
(OUT/'audit_original_task.json').write_text(json.dumps({'criterion':'Original (a+b) mod 4 accuracy across all 16 operand combinations, after credit and after subsequent 64-step new-task learning, first four prespecified seeds','results':results},indent=2))
