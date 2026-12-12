"""Anonymous CSV-only inference of periodic boundary masks, one window and one slope."""
import csv
import itertools
import json
from pathlib import Path
import sys
import numpy as np


def all_masks():
    unique=set()
    for count in range(1,5):
        for gaps in itertools.product(range(3,9),repeat=count):
            p=sum(gaps)
            if p>25:
                continue
            boundary=list(np.cumsum((0,)+gaps[:-1]))
            for shift in range(p):
                bits=sum(1<<int((b+shift)%p) for b in boundary)
                if (p,bits) in unique:
                    continue
                smaller=any(p%k==0 and all(((bits>>i)^(bits>>(i%k)))&1==0 for i in range(p))
                            for k in range(1,p))
                if not smaller:
                    unique.add((p,bits))
    return sorted(unique)


def fields(file,split,gap):
    with file.open() as f:
        rows=[r for r in csv.DictReader(f) if r['split']==split and int(r['gap'])==gap]
    ns=sorted({int(r['n']) for r in rows});ds=sorted({int(r['d']) for r in rows})
    assert len(ns)*len(ds)==len(rows)
    rows.sort(key=lambda r:(int(r['d']),int(r['n'])))
    n,d=np.meshgrid(ns,ds)
    obs=[]
    for r in rows:
        own=float(r['ii'])+float(r['jj'])
        cross=float(r['ji'])+float(r['ij'])
        obs.append(cross/max(own,1e-12))
    y=np.array(obs).reshape(len(ds),len(ns))
    return n,d,y-y.mean(axis=-1,keepdims=True)


def ends(n,d,span,bits,gap):
    j=n-d-1
    residues=np.arange(span)
    boundaries=[k for k in range(span) if bits>>k&1]
    # For each j, the next strict boundary marks the end of its current block.
    dist=np.array([min((b-r-1)%span for b in boundaries) for r in residues])
    same=np.ones(n.shape,dtype=bool)
    for skip in range(gap):
        same&=~np.isin((j-skip)%span,boundaries)
    return same,j+dist[j%span]


def regress(x,y):
    flat=x.reshape(x.shape[0],-1)
    y=y.reshape(-1)
    energy=(flat*flat).sum(1)
    slopes=np.maximum(0,(flat@y)/np.maximum(energy,1e-15))
    r2=1-((y[None,:]-slopes[:,None]*flat)**2).sum(1)/max((y*y).sum(),1e-15)
    return slopes,r2


def pattern(n,d,mask,window,gap):
    same,end=ends(n,d,*mask,gap)
    x=(same&(end<=n+1-window)).astype(float)
    return x-x.mean(-1,keepdims=True)


def run(file,masks):
    n,d,y=fields(file,'fit',1)
    nt,dt,yt=fields(file,'test',1)
    nt2,dt2,yt2=fields(file,'test',2)
    rank=[]
    for mask in masks:
        # The highest fitted d are 23 and 27, eligible irrespective of W for
        # most configurations. Ranking models the hypothesized asymptotic phase.
        same,_=ends(n[-2:],d[-2:],*mask,1)
        xf=same.astype(float)
        xf-=xf.mean(-1,keepdims=True)
        _,rr=regress(xf[None],y[-2:])
        rank.append((-rr[0],mask))
    top=[m for _,m in sorted(rank)[:512]]
    ws=np.arange(2,19)
    best=-np.inf
    winners=[]
    for mask in top:
        same,end=ends(n,d,*mask,1)
        x=(same[None]&(end[None]<=n[None]+1-ws[:,None,None])).astype(float)
        x-=x.mean(axis=-1,keepdims=True)
        slopes,r2=regress(x,y)
        mx=r2.max()
        if mx>best+1.e-10:
            best=mx;winners=[]
        if abs(mx-best)<=1.e-10:
            for i in np.flatnonzero(abs(r2-best)<=1.e-10):
                winners.append((mask,int(ws[i]),float(slopes[i])))
    out=[]
    for (p,bits),w,a in winners:
        boundaries=[i for i in range(p) if bits>>i&1]
        widths=[(boundaries[(i+1)%len(boundaries)]-b)%p or p for i,b in enumerate(boundaries)]
        def forecast(nn,dd,yy,gap):
            xx=pattern(nn,dd,(p,bits),w,gap)
            return 1-((yy-a*xx)**2).sum()/max((yy**2).sum(),1.e-12)
        out.append(dict(period=p,boundaries=boundaries,ordered_widths=widths,window=w,slope=a,
                        held_adj_r2=forecast(nt,dt,yt,1),held_gap2_r2=forecast(nt2,dt2,yt2,2)))
    return dict(endpoint=file.stem,fit_r2=best,winners=out)


def main():
    directory,target=map(Path,sys.argv[1:3])
    masks=all_masks()
    result=[run(path,masks) for path in sorted(directory.glob('*.csv'))]
    target.write_text(json.dumps(dict(candidate_masks=len(masks),top_for_full_fit=512,rows=result),indent=2))


if __name__=='__main__':
    main()
