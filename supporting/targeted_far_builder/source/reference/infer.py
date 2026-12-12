"""Fit the phase of old-record coupling and forecast its modulation at unseen lengths."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np


def centered(x,groups):
    result=x.copy()
    for g in np.unique(groups):
        inds=groups==g
        result[inds]-=x[inds].mean()
    return result


def unpack(rows):
    n,d=(np.array([int(r[k]) for r in rows]) for k in ('n','d'))
    direct=np.array([float(r['ii'])+float(r['jj']) for r in rows])
    cross=np.array([float(r['ji'])+float(r['ij']) for r in rows])
    y=cross/np.maximum(direct,1e-12)
    return n,d,centered(y,d)


def pattern(n,d,span,window,phase):
    j=n-d-1
    end=((j+phase)//span+1)*span-phase-1
    membership=((j+phase)//span==(j-1+phase)//span)&(end<=n+1-window)
    return centered(membership.astype(float),d)


def coefficient(x,y):
    return float(np.dot(x,y)/max(np.dot(x,x),1e-12))


def score(x,y,coef):
    return float(1-np.dot(y-coef*x,y-coef*x)/max(np.dot(y,y),1e-12))


def fit(path):
    with path.open() as f:r=list(csv.DictReader(f))
    n,d,y=unpack([v for v in r if v['split']=='fit'])
    nt,dt,yt=unpack([v for v in r if v['split']=='test'])
    choices=[]
    for b in range(2,9):
        for w in range(2,21):
            for phase in range(b):
                x=pattern(n,d,b,w,phase)
                slope=max(0.,coefficient(x,y))
                choices.append((score(x,y,slope),b,w,phase,slope))
    best=max(v[0] for v in choices)
    winning=[v for v in choices if abs(v[0]-best)<1e-10]
    predictions=[score(pattern(nt,dt,b,w,p),yt,a) for _,b,w,p,a in winning]
    actual=pattern(nt,dt,4,8,0)
    return dict(run=path.stem,configs=[list(z[1:4]) for z in winning],fit_r2=best,
                heldout_r2=[min(predictions),max(predictions)],
                actual_pattern_coef_test=coefficient(actual,yt),
                avg_pcorrect_test=float(np.mean([float(v['p_correct']) for v in r if v['split']=='test'])))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument('directory',type=Path);p.add_argument('output',type=Path)
    args=p.parse_args();res=[fit(f) for f in sorted(args.directory.glob('*.csv'))]
    args.output.write_text(json.dumps(res,indent=2))
