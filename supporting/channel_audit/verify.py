"""Reconstruct every input cell statistic from archived probability and token observations."""
import csv,json
from pathlib import Path
import numpy as np
p=Path(__file__).resolve().parent
cells=[(r['split'],r['n'],r['d']) for r in json.loads((p/'fixture_hashes.json').read_text())]
result={}; nmodels=0
for file in sorted((p/'records').glob('*.npz')):
    data=np.load(file);ps=data['prob'];ids=data['greedy'];assert ps.shape==(109,2,3,48,16) and ids.shape==ps.shape[:-1] and np.array_equal(ps.argmax(-1),ids);assert np.max(np.abs(ps.sum(-1)-1))<3e-7
    lookup={key:i for i,key in enumerate(cells)};errs=[]
    with file.with_suffix('.csv').open() as f:
        for r in csv.DictReader(f):
            k=int(r['budget']);i=lookup[r['split'],int(r['n']),int(r['d'])]
            if r['channel']=='greedy': v=(ids[i,:,1:,:k]!=ids[i,:,:1,:k]).mean(-1)
            else:v=(np.abs(ps[i,:,1:,:k]-ps[i,:,:1,:k]).sum(-1)*.5).mean(-1)
            actual=np.array([float(r[t]) for t in ('ii','ij','ji','jj')]);errs.append(float(np.abs(actual-v.reshape(-1)).max()))
    assert len(errs)==109*6 and max(errs)<3e-7;nmodels+=1;result[file.stem]=max(errs)
assert nmodels==10
(p/'verification.json').write_text(json.dumps({'saved_endpoints':nmodels,'unique_query_responses':109*6*48*nmodels,'max_reconstruction_discrepancy':max(result.values()),'per_run':result},indent=2)); print('verified',nmodels,max(result.values()))
