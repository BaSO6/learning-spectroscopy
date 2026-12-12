"""This program has no model keys. Seal estimates before joining any ground truth."""
from pathlib import Path
import json
import hashlib
import numpy as np
from gateway import Replay

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
FIT_N=tuple(range(38,46))
TEST_N=tuple(range(47,52))
FIT_D=(1,3,5,7,9,11,15,19)
TEST_D=(2,4,8,10,17,25)
COARSE=(3,7,11,19)
CFG=np.array([(b,w,p) for b in range(2,9) for w in range(2,21) for p in range(b)])


def binary_table(ds,ns):
    block,w,phase=CFG.T[:,:,None,None]
    j=np.array(ns)[None,None,:]-np.array(ds)[None,:,None]-1
    last=((j+phase)//block+1)*block-phase-1
    return (((j+phase)//block==(j-1+phase)//block)&(last<=np.array(ns)+1-w)).astype(float)


def tv_lower(id1,p1,id2,p2):
    low1=np.zeros(16);low2=np.zeros(16)
    high1=np.full(16,min(p1.min(),max(0,1.-p1.sum()+2.e-7)))
    high2=np.full(16,min(p2.min(),max(0,1.-p2.sum()+2.e-7)))
    low1[id1]=high1[id1]=p1;low2[id2]=high2[id2]=p2
    # TV equals both total positive mass change and total negative mass change.
    return max(np.maximum(low1-high2,0.).sum(),np.maximum(low2-high1,0.).sum())


def observe(read,channel,ns,ds,trials,store):
    for d in ds:
        for n in ns:
            bucket=store.setdefault((n,d),[])
            for t in trials:
                obs=read(channel,n,d,t)
                if channel=='greedy':
                    matrix=(obs[:,1:]!=obs[:,0,None]).astype(float)
                else:
                    ids,p=obs
                    matrix=np.array([[tv_lower(ids[q,0],p[q,0],ids[q,e],p[q,e]) for e in (1,2)] for q in range(2)])
                bucket.append((matrix[0,0]+matrix[1,1],matrix[0,1]+matrix[1,0]))


def extract(store,ns,ds):
    y=[];weight=[];component=[]
    for d in ds:
        rows=[np.mean(store[n,d],axis=0) for n in ns]
        count=len(store[ns[0],d])
        assert all(len(store[n,d])==count for n in ns)
        own,cross=np.array(rows).T
        y.append(cross/(own+.05));weight.append(count);component+=own.tolist()
    y=np.array(y);y-=y.mean(-1,keepdims=True)
    return y,np.array(weight),float(np.mean(component))


def fit(store,ds):
    y,weights,own=extract(store,FIT_N,ds)
    x=binary_table(ds,FIT_N)
    x-=x.mean(axis=-1,keepdims=True)
    h=np.sqrt(weights)[None,:,None]
    xx=(x*h).reshape(len(CFG),-1);yy=(y*h[0]).reshape(-1)
    slopes=np.maximum(0,xx@yy / np.maximum(1.e-15,(xx*xx).sum(1)))
    scores=1.-((xx*slopes[:,None]-yy)**2).sum(1)/max(1.e-15,yy@yy)
    return scores,slopes,own


def run(read,channel):
    data={}
    observe(read,channel,FIT_N,COARSE,[0,1,2],data)
    scores,_,_=fit(data,COARSE)
    cutoff=np.sort(scores)[-64]
    cand=scores>=cutoff-1.e-10
    all_x=binary_table(FIT_D,FIT_N)[cand]
    priority=all_x.var(0).mean(-1)/np.array([1.5 if d in COARSE else 1. for d in FIT_D])
    selected=sorted(FIT_D,key=lambda d:(-priority[FIT_D.index(d)],d))[:3]
    observe(read,channel,FIT_N,selected,[9,10,11],data)
    ds=sorted(set(COARSE)|set(selected))
    final,slopes,train_direct=fit(data,ds)
    winners=np.flatnonzero(final>=final.max()-1.e-10)
    frozen_candidates=CFG[winners].tolist()
    confirmation={}
    observe(read,channel,TEST_N,TEST_D,[29,30,31],confirmation)
    yt,_,test_direct=extract(confirmation,TEST_N,TEST_D)
    x=binary_table(TEST_D,TEST_N)[winners]
    x-=x.mean(axis=-1,keepdims=True)
    sst=float((yt*yt).sum())
    r2=1-((x*slopes[winners,None,None]-yt)**2).sum(axis=(1,2))/max(1.e-15,sst)
    valid=min(train_direct,test_direct)>.05 and sst>1.e-15 and min(slopes[winners])>0 and r2.min()>=.10
    return dict(selected_d=selected,stage1_candidates=int(cand.sum()),winning=frozen_candidates,
                fit_r2=float(final.max()),test_r2=[float(r2.min()),float(r2.max())],
                train_direct=train_direct,test_direct=test_direct,accept=bool(valid))


def main():
    archive=ROOT/'channel_audit';metadata=json.loads((archive/'fixture_hashes.json').read_text())
    rows=[]
    for path in sorted((archive/'records').glob('*.npz')):
        gateway=Replay(path,metadata)
        # Each blind program gets only its own observation via this callable.
        attempts={c:run(gateway.query,c) for c in ('greedy','top5')}
        rows.append(dict(endpoint=path.stem,results=attempts,cost=gateway.cost()))
    out=HERE/'sealed_predictions.json'
    if out.exists():
        raise RuntimeError('The sealed one-shot replay already exists.')
    out.write_text(json.dumps(rows,indent=2))
    (HERE/'predictions.sha256').write_text(hashlib.sha256(out.read_bytes()).hexdigest()+'\n')


if __name__=='__main__':
    main()
