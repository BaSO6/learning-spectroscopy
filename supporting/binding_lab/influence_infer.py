"""Estimate position coupling, and count groups measurably affected by each query."""
import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np

DEV = [31,36,40,45]


def metrics(rows):
    n,i,j=(np.array([int(r[k]) for r in rows]) for k in ('n','i','j'))
    ii,ij,ji,jj=(np.array([float(r[k]) for r in rows]) for k in ('ii','ij','ji','jj'))
    direct=ii+jj
    ratio=(ij+ji)/np.maximum(direct,1e-12)
    # 0 independent pair, 1 mutually coupled, 2 neither site has measurable influence.
    observed=np.where(direct<.01,2,np.where(ratio>=.4,1,0))
    known=(direct<.01)|(ratio>=.4)|(ratio<=.2)
    return n,i,j,observed,known


def classes(n,i,j,model):
    kind,w,bits=model
    if kind=="drop":
        return np.where(j<n-w,2,0)
    linked=(j<n-w)
    for delta in range(int((j-i).max())):
        linked &= ((i+delta)>=j)|bits[(i+delta)%len(bits)]
    return linked.astype(int)


def fit_models(data):
    n,i,j,y,keep=data
    library=[('dense',0,np.zeros(1,dtype=bool))]
    library.extend(('drop',w,None) for w in range(1,19))
    for period in range(1,25):
        for w in range(19):
            old=(j<n-w)&keep
            positive=np.bincount(i[old&(y==1)]%period,minlength=period)
            total=np.bincount(i[old] % period,minlength=period)
            if (total==0).any(): continue
            bits=positive*2>total
            if bits.any():
                library.append(('periodic',w,bits))
    costs=[int(((classes(n,i,j,m)!=y)&keep).sum()) for m in library]
    best=min(costs)
    models=[m for m,cost in zip(library,costs) if cost==best]
    # Among exact tied fits, prefer the smallest repeating pattern.
    complexity=lambda m: 0 if m[0] in ('drop','dense') else len(m[2])
    k=min(map(complexity,models))
    best_models=[m for m in models if complexity(m)==k]
    return best_models,best


def group_ids(n,m):
    kind,w,bits=m
    if kind=='drop':
        return np.where(np.arange(n)<n-w,-1,np.arange(n))
    i=np.arange(n-1)
    coupled=classes(np.full(n-1,n),i,i+1,m)==1
    return np.r_[0,np.cumsum(~coupled)]


def affected(file,m,threshold):
    cases={}
    with gzip.open(file,'rt') as f:
        for line in f:
            n,t,q,effect=json.loads(line)
            groups=group_ids(n,m)
            ids=set(groups[(np.array(effect)>=threshold)&(groups>=0)].tolist())
            cases.setdefault((n,t),[]).append(ids)
    by_length={}
    for n in sorted({key[0] for key in cases}):
        pairs=[v for k,v in cases.items() if k[0]==n]
        counts=[len(affected) for pair in pairs for affected in pair]
        similarity=[len(a&b)/len(a|b) if a|b else 1 for a,b in pairs]
        by_length[n]={'median_support':float(np.median(counts)), 'median_jaccard':float(np.median(similarity)),
                      'count_range':[int(min(counts)),int(max(counts))]}
    small=all(r['median_support']<7 and r['median_jaccard']<.6 for r in by_length.values())
    counts=[r['median_support'] for r in by_length.values()]
    return by_length, bool(small and max(counts)-min(counts)<=1)


def inspect(path):
    with gzip.open(path,'rt') as f: rows=list(csv.DictReader(f))
    dev=metrics([r for r in rows if int(r['n']) in DEV])
    test=metrics([r for r in rows if int(r['n']) not in DEV])
    n,i,j,yt,mt=test
    models,errors=fit_models(dev)
    mode=int(np.bincount(dev[3][dev[4]]).argmax())
    baseline=float(np.mean(yt[mt]==mode))
    yhat=[classes(n,i,j,m) for m in models]
    test_acc=[float(np.mean(a[mt]==yt[mt])) for a in yhat]
    rid=path.name.partition('.')[0]
    supports={}
    for cutoff in (1e-6,1e-4):
        stats,small=affected(path.parent/(rid+'.jsonl.gz'),models[0],cutoff)
        supports[str(cutoff)]={'by_length':stats,'few_query_dependent':small}
    return dict(run=rid,fit_acc=1-errors/int(dev[4].sum()),
                fits=[{'type':t,'window':w,'adjacent_mask':([] if bits is None else bits.astype(int).tolist())} for t,w,bits in models],
                train_coverage=float(dev[4].mean()),test_coverage=float(mt.mean()),
                heldout_score_range=[min(test_acc),max(test_acc)],baseline=baseline,support=supports)


def main():
    a=argparse.ArgumentParser()
    a.add_argument('directory',type=Path)
    a.add_argument('output',type=Path)
    args=a.parse_args()
    results=[inspect(f) for f in sorted(args.directory.glob('*.csv.gz'))]
    args.output.write_text(json.dumps(results,indent=2))


if __name__=='__main__':
    main()
