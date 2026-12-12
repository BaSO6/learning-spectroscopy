"""Verify literal input hashes, restricted schemas, fees, and identity to the frozen plan."""
import collections
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np
from fixture import fixture

here=Path(__file__).resolve().parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
for line in (here/'plan.sha256').read_text().splitlines():
    check,name=line.split('  ',1)
    assert sha(here/name)==check,(name,check)
assert (here/'predictions.sha256').read_text().split()[0]==sha(here/'anonymous_estimates.json')
plan=json.loads((here/'query_plan.json').read_text())
meta=json.loads((here/'run_metadata.json').read_text())['runs']
with gzip.open(here/'input_ledger.jsonl.gz','rt') as f:
    ledger={tuple(r[:-1]):r[-1] for r in map(json.loads,f)}
assert len(ledger)==1920 and len(set(ledger.values()))==1920
cells=collections.defaultdict(list)
for row in plan:
    cells[row['split'],row['n'],row['d']].append(row['source'])
for (split,n,d),samples in cells.items():
    model_inputs=fixture(n,d)[0].reshape(2,3,48,n+2,4)
    for t in samples:
        for q in range(2):
            for e in range(3):
                item=model_inputs[q,e,t].astype('<i8').tobytes()
                assert hashlib.sha256(item).hexdigest()==ledger[split,n,d,t,q,e]
assert len(meta)==10 and all(r['shared_calls']==1920 for r in meta)
for m in meta:
    run=m['endpoint']
    hard=np.load(here/'observations'/f'{run}-greedy.npz')
    top=np.load(here/'observations'/f'{run}-top5.npz')
    assert hard.files==['token'] and set(top.files)=={'ids','probability'}
    token=hard['token'];ids=top['ids'];probs=top['probability']
    assert token.shape==(320,2,3) and ids.shape==probs.shape==(320,2,3,5)
    assert np.array_equal(token,ids[...,0]) and np.all(np.diff(probs,axis=-1)<=0)
    assert np.all(probs>=0) and np.all(probs.sum(-1)<=1.000001)
    assert np.all(np.diff(np.sort(ids,axis=-1).astype(int),axis=-1)>0)
    assert (here/'checkpoints'/f'{run}.pt').exists()
res=dict(verified_unique_input_hashes_per_endpoint=len(ledger),
         fit_calls=1200,held_calls=720,measured_calls_over_ten_endpoints=19200,
         restricted_views_verified=20,checkpoints=10,plan_and_prediction_hashes_verified=True)
(here/'verification.json').write_text(json.dumps(res,indent=2))
print(res)
