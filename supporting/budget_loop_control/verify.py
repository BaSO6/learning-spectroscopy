"""Verify local fixture identity, channel budget, frozen estimates and public checkpoints."""
import ast
import csv
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
def load(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    audit=load(HERE/'observing_audit.json')
    assert sha(ROOT/'budget_pilot/query_plan.json')==sha(HERE/'query_plan.json')==audit['query_plan_sha256']
    assert sha(ROOT/'cache_lab/model.py')==audit['model_sha256']
    src=ROOT/'channel_audit/observe.py';assert sha(src)==audit['fixture_generator_sha256']
    # Load the exact NumPy fixture constructor without requiring GPU training packages.
    tree=ast.parse(src.read_text())
    nodes=[n for n in tree.body if (isinstance(n,ast.FunctionDef) and n.name=='fixture') or (isinstance(n,ast.Assign) and any(isinstance(v,ast.Name) and v.id=='SEED' for v in n.targets))]
    ns={'np':np};exec(compile(ast.Module(nodes,type_ignores=[]),str(src),'exec'),ns)
    fixtures=load(HERE/'fixture_manifest.json')
    assert len(fixtures)==70
    for f in fixtures:
        n=f['n'];x,_=ns['fixture'](n,f['d']);panel=x.reshape(2,3,48,n+2,4)
        sub=np.stack([panel[:,:,s] for s in f['indices']]).reshape(-1,n+2,4)
        assert list(sub.shape)==f['input_shape']
        assert hashlib.sha256(sub.astype('<i8').tobytes()).hexdigest()==f['sha256']
    assert sum(f['input_shape'][0] for f in fixtures)==1920
    remote=load(HERE/'remote_audit/anonymous_estimates.json')
    local=load(HERE/'anonymous_estimates.json')
    assert len(local)==len(remote)==4
    for x,y in zip(local,remote):
        for k in x:
            if k in ('heldout_r2','fit_r2') and x[k] is not None:
                assert np.allclose(x[k],y[k],atol=1e-10,rtol=0)
            else:assert x[k]==y[k]
    key=load(HERE/'sealed_key.json')
    assert sorted(m['seed'] for m in key.values())==[2201,2202]
    summary=[]
    for eid,t in key.items():
        assert sha(ROOT/'cache_lab/results/runs'/t['file'])==t['sha256']
        with np.load(HERE/'observations'/f'{eid}-top5.npz') as p, np.load(HERE/'observations'/f'{eid}-greedy.npz') as g:
            assert set(p.files)=={'ids','probability'} and set(g.files)=={'token'}
            assert p['ids'].shape==p['probability'].shape==(320,2,3,5)
            assert np.array_equal(g['token'],p['ids'][...,0])
        for r in local:
            if r['run']==eid:summary.append(dict(seed=t['seed'],mode=t['mode'],**r))
    sys.path.insert(0,str(ROOT/'position_confirmation'))
    from reference.infer import unpack
    cells=list(csv.DictReader((HERE/'cells.csv').open()))
    for r in summary:
        r['centered_signal_sum_squares']={}
        for k in ('fit','test'):
            group=[c for c in cells if c['run']==r['run'] and c['channel']==r['channel'] and c['split']==k and float(c['ii'])+float(c['jj'])>0]
            _,_,s=unpack(group);r['centered_signal_sum_squares'][k]=float(s@s)
    result=dict(records=summary,counts={ch:dict(false_accept=sum(r['accepted'] for r in summary if r['channel']==ch),control_endpoints=2) for ch in ('top5','greedy')},
                local_verification=dict(matching_selected_cell_hashes=70,matching_checkpoints=2,remote_estimates_reproduced=4,queries_per_endpoint=1920))
    (HERE/'results.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':main()
