"""Offline verification from a full evidence bundle (Python 3.10+, NumPy)."""
from pathlib import Path
import hashlib,json
import numpy as np
import analyze
P=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def hashes(root,manifest):
    for line in (root/manifest).read_text().splitlines():
        h,name=line.split(None,1);assert sha(root/name.strip())==h,name
def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):compare(x,y)
    elif isinstance(a,(int,float)):assert np.isclose(a,b,atol=1e-8)
    else:assert a==b
def main():
    for f in ('transport_before.sha256','ouro_before.sha256','terminal_before.sha256','predictions/seal.sha256'):
        hashes(P,f)
    for name in ('e1','e2','ouro','terminal'):
        compare(getattr(analyze,name)(),read(P/(name+'.json')))
    tr=P/'tracer';hashes(tr,'frozen.sha256');hashes(tr,'modular/before.sha256')
    import sys
    sys.path.insert(0,str(tr));import score
    rows,_=score.collect(True);scores=read(tr/'scores.json')
    assert len(rows)==12; compare(rows,scores['checkpoints']);compare(score.train_rule(rows),scores['rule'])
    assert sha(tr/'depth_rule.json')==(tr/'depth_rule.sha256').read_text()
    ds=[read(i) for i in sorted((tr/'adapters').glob('*/finished.json'))]
    assert len(ds)==12 and len({r['hash'] for r in ds})==12
    for r in ds:assert sha(tr/'adapters'/f"{r['seed']}_{r['arm']}"/'adapter_model.safetensors')==r['hash']
    dense={}
    for seed in (173,347,619):
        av=lambda arm:np.load(tr/'dense'/f'{seed}_{arm}.npz')['scores'].mean((0,1))
        a,b,b0=map(av,('A','B','B0'));dense[seed]=[a[0]-b[0],b[1]-b0[1]]
    s=read(tr/'modular/results.json');score.Q=read(tr/'modular/cases.json');score.HERE=tr/'modular'
    base=score.read('base')
    for arm in ('A','B','B0','C'):
        v=score.read('619_'+arm)
        compare((v['m']-base['m']).mean((0,1)).tolist(),s['margins']['619_'+arm]['family'][1])
    assert all(r['stop_error']==0 for r in read(tr/'depth_audit.json'))
    return dict(full_raw_recomputed=True,synthetic_development=8,synthetic_forecast=10,public_cache_adapters=6,
        tracer_training_runs=12,tracer_test_questions=256,external_modular_questions=256,dense_alternate_contrasts=dense)
if __name__=='__main__':
    print(json.dumps(main(),indent=2))
