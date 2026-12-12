"""Recompute two reported experiments from public artifacts, without loading weights."""
import ast
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'cache_lab'))
from cases import training


def load_fixture():
    # Load only the original numpy fixture function; the estimator/torch are not needed.
    p=ROOT/'mechanism_study/position_transfer/measure.py'
    tree=ast.parse(p.read_text())
    obj=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='fixture')
    scope={'np':np}
    exec(compile(ast.Module(body=[obj],type_ignores=[]),str(p),'exec'),scope)
    return scope['fixture']


def parse(prompt):
    lines=prompt.splitlines()
    z=[]
    for line in lines[:-1]:
        s=line.split()
        if s[0]=='SET':
            key=int(s[1][1:])
            z.append([key//8,key%8,ord(s[2])-65,0])
        else:
            assert s[0]=='SLOT'
            z.append([4,8,ord(s[1])-65,1])
    if not z or z[-1][3]!=1:
        z.append([4,8,16,1])
    read,mode,key,end=lines[-1].split()
    assert read=='READ' and mode in ('OLD','NEW') and end=='='
    val=int(key[1:])
    z.append([val//8,val%8,16,2+int(mode=='NEW')])
    return z


def books():
    root=ROOT/'probe_dataset/data'
    manifest=json.loads((root/'manifest.json').read_text())
    for name,sha in manifest['sha256'].items():
        assert hashlib.sha256((root/name).read_bytes()).hexdigest()==sha
    rng=np.random.default_rng(12601)
    count=0
    with gzip.open(root/'train_events.jsonl.gz','rt') as f:
        for _ in range(640):
            x,y=training(rng,80)
            batch=[]
            for j in range(80):
                rec=json.loads(next(f))
                assert rec['id']==count and ord(rec['answer'])-65==y[j]
                batch.append(parse(rec['prompt']))
                count+=1
            assert np.array_equal(np.array(batch),x)
        assert f.readline()==''
    fixture=load_fixture()
    hist=0
    with gzip.open(root/'paired_positions.jsonl.gz','rt') as f:
        for split,ns,ds in [('fit',range(38,46),(1,3,5,7,9,11,15,19)),
                            ('heldout',range(47,52),(2,4,6,8,10,13,17,21,25))]:
            for n in ns:
                for d in ds:
                    x,labels=fixture(n,d)
                    expected=x.reshape(2,3,32,n+2,4)
                    records=[json.loads(next(f)) for _ in range(32)]
                    for q in (0,1):
                        for e in (0,1,2):
                            rebuilt=[]
                            for trial,row in enumerate(records):
                                assert row['id']==f'{split}-{n}-{d}-{trial}'
                                h=row['history'].copy()
                                if e:
                                    pos=row['first_edit' if e==1 else 'second_edit']
                                    h[pos]=h[pos].rsplit(' ',1)[0]+' '+row['replacement']
                                rebuilt.append(parse('\n'.join(h+[row['questions'][q]])))
                            assert np.array_equal(np.array(rebuilt),expected[q,e])
                    hist+=len(records)
        assert f.readline()==''
    return dict(training_tensors_and_gold=count,histories=hist,paired_inference_tensors=6*hist,
                original_generator_rows_match=True,hashes=True)


def doses():
    maps=np.stack([np.random.default_rng(k).permutation(8) for k in np.random.SeedSequence(739021).spawn(12)])
    recs=defaultdict(list)
    for p in sorted((ROOT/'exposure_lab/endpoints').glob('*.json')):
        r=json.loads(p.read_text())
        dose,late=np.array(r['dose']),np.array(r['late'])
        bounds=[]
        for d,z in enumerate(r['probes']):
            assert d==z['domain']
            probs=[]
            for i,(ids,ps) in enumerate(zip(z['top20_ids'],z['top20_p'])):
                assert len(set(ids))==len(ps)==20
                goal=int(maps[d,i])
                if goal in ids:
                    value=ps[ids.index(goal)]
                    probs.append((value,value))
                else:
                    cap=min(min(ps),max(0,1-sum(ps)+2e-7))
                    probs.append((0.,cap))
            avg=np.mean(probs,axis=0)
            assert np.allclose(avg,z['interval'],atol=2e-7,rtol=0)
            bounds.append(avg)
        bounds=np.array(bounds)
        pred=np.zeros(8,dtype=int);pred[np.argsort(bounds.mean(1))]=[0,0,8,8,32,32,96,96]
        diffs=[(i,j) for i in range(8) for j in range(8) if dose[i]<dose[j]]
        score=sum(bounds[i,1]<bounds[j,0] for i,j in diffs)
        times=[]
        for d in (8,32,96):
            i=np.flatnonzero((dose==d)&~late)[0];j=np.flatnonzero((dose==d)&late)[0]
            times.append(int(bounds[j,0]>bounds[i,1])-int(bounds[i,0]>bounds[j,1]))
        assert len(diffs)==24 and r['ordered']==score and list(pred)==r['assigned'] and times==r['within_dose_timing']
        recs[r['timing'],r['lr']].append((int(np.sum(pred==dose)),int(score),times,r['seed']))
    ans={}
    for (schedule,lr),rows in recs.items():
        assert len({r[3] for r in rows})==6
        ans[f'{schedule}_{lr}']=dict(domain_hits=sum(r[0] for r in rows),n_domains=8*len(rows),
                                    ordered=sum(r[1] for r in rows),n_cross_dose=24*len(rows),
                                    later_correct=sum(k==1 for r in rows for k in r[2]),
                                    n_within_dose=3*len(rows),later_correct_by_dose=
                                    [sum(r[2][i]==1 for r in rows) for i in range(3)])
    return ans


if __name__=='__main__':
    z=dict(exposure=doses(),benchmark=books())
    (ROOT/'mechanism_study/independent_audit.json').write_text(json.dumps(z,indent=2))
    print(json.dumps(z))
