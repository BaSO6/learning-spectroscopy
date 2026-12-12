"""Predeclared Top-20-only factorial, composite prediction and hidden operator readout."""
import csv
from collections import defaultdict
import gzip
import json
from pathlib import Path
from statistics import mean

ROOT=Path(__file__).resolve().parent/'results'; MODES=('F','K','V','KV','FAR'); MEASURE=('new','old')

def add(a,b): return (a[0]+b[0],a[1]+b[1])
def sub(a,b): return (a[0]-b[1],a[1]-b[0])
def mid(a):return (a[0]+a[1])*.5
def avg(seq):return tuple(mean(t[i] for t in seq) for i in (0,1))
def clipped(a):return tuple(min(1.,max(0.,v)) for v in a)
def distance(a,b):return (max(0.,max(a[0],b[0])-min(a[1],b[1])),max(abs(a[1]-b[0]),abs(b[1]-a[0])))
def mean_dist(a,b,features):return (mean(abs(mid(a[k])-mid(b[k])) for k in features),*avg([distance(a[k],b[k]) for k in features]))
def col(key):return key[0] in (4,20) and key[1]==0

def main():
    data={}; validation=[]; grouped=defaultdict(list)
    for path in sorted(ROOT.glob('plain*_s*.jsonl.gz')):
        count=0; censored=0; widest=0; seen=set();max_gap=0
        with gzip.open(path,'rt') as fh:
            for line in fh:
                r=json.loads(line); mode=r['mode']; case=(r['i'],r['d'],r['conflict'],r['q']); run=(r['seed'],r['train']); key=(run,mode,case)
                assert key not in data;assert sorted(r['top20_p'],reverse=True)==r['top20_p'] and len(set(r['top20_ids']))==20
                p=dict(zip(r['top20_ids'],r['top20_p'])); u=max(0.,min(r['top20_p'][-1],1-sum(p.values()))); obs={}
                for lab in MEASURE:
                    value=p.get(r['ids'][lab]); interval=(0.,u) if value is None else (value,value); obs[lab]=interval
                    err=max(0.,r['p_full'][lab]-interval[1],interval[0]-r['p_full'][lab]);max_gap=max(max_gap,err);censored+=value is None;widest=max(widest,interval[1]-interval[0]);grouped[(run,mode,(r['d'],r['conflict'],r['q'],lab))].append(interval)
                data[key]=obs;count+=1
        assert count==2880 and max_gap<2e-6; validation.append(dict(run=path.name,rows=count,censored_target_observations=censored,max_singleton_bound_width=widest,full_outside_bound_max=max_gap))
    assert len(data)==17280
    feats=sorted({feat for run,op,feat in grouped}); support=[x for x in feats if col(x)]; held=[x for x in feats if not col(x)]; assert len(support)==16 and len(held)==32
    means=defaultdict(dict)
    for (run,op,feat),vs in grouped.items(): assert len(vs)==24;means[run,op][feat]=avg(vs)
    runs=sorted({run for run,op in means}); casekeys=sorted({ck for run,op,ck in data}); assert len(runs)==6 and len(casekeys)==576
    table=[]; composite=defaultdict(lambda:defaultdict(list)); factor=defaultdict(lambda:defaultdict(list))
    for run in runs:
        for ck in casekeys:
            i,d,c,q=ck
            for lab in MEASURE:
                vals={op:data[run,op,ck][lab] for op in MODES}
                effects={'K-F':sub(vals['K'],vals['F']),'V-F':sub(vals['V'],vals['F']),'KV-F':sub(vals['KV'],vals['F']),'interaction':sub(sub(vals['KV'],vals['K']),sub(vals['V'],vals['F'])),'FAR-F':sub(vals['FAR'],vals['F'])}
                for name,eff in effects.items():
                    factor[run,name,lab]['all'].append(eff);factor[run,name,lab][(d,c,q)].append(eff)
                pred=clipped(add(vals['K'],sub(vals['V'],vals['F'])))
                for name,forecast in [('F',vals['F']),('K',vals['K']),('V',vals['V']),('K+V-F',pred)]:
                    residual=distance(forecast,vals['KV']); point=abs(mid(forecast)-mid(vals['KV']))
                    composite[run,name,lab]['all'].append((point,*residual));composite[run,name,lab][(d,c,q)].append((point,*residual))
    def save(file,rows):
        with (ROOT/file).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    frows=[]; crows=[]
    for (run,name,lab),groups in factor.items():
        for k,vs in groups.items():
            lo,hi=avg(vs); frows.append(dict(seed=run[0],train=run[1],effect=name,label=lab,cell=str(k),n=len(vs),mean_lo=lo,mean_hi=hi,mean_mid=(lo+hi)/2,mean_abs=mean(abs(mid(v)) for v in vs)))
    for (run,name,lab),groups in composite.items():
        for k,vs in groups.items():
            m,lo,hi=[mean(v[j] for v in vs) for j in range(3)]; crows.append(dict(seed=run[0],train=run[1],predictor=name,label=lab,cell=str(k),n=len(vs),mae=m,error_lo=lo,error_hi=hi))
    save('factorial.csv',frows);save('composition.csv',crows)
    library={}
    for run in runs:
        if run[0]==505: continue
        for op in ('F','K','V'): library[run,op]=means[run,op]
        library[run,'KV']={k:clipped(add(means[run,'K'][k],sub(means[run,'V'][k],means[run,'F'][k]))) for k in feats}
    # Remaining variation across seeds/unknown training mechanisms from available single-operator calibration models.
    hi_thr=max(min(mean_dist(means[r,o],oprof,support)[2] for (r2,o2),oprof in library.items() if r2[0]!=r[0] and o2==o) for (r,o) in library if o!='KV')
    def tag(k):return f'{k[0][0]}/{k[0][1]}/{k[1]}'
    blind=[]
    for run in runs:
        if run[0]!=505:continue
        for op in MODES:
            target=means[run,op];dist={k:mean_dist(target,profile,support) for k,profile in library.items()}
            nearest=min(dist,key=lambda k:(dist[k][0],k)); full=min((k for k in dist if k[1]=='F'),key=lambda k:(dist[k][0],k))
            candidates={name:min(d[1] for k,d in dist.items() if k[1]==name) for name in ['F','K','V','KV']}
            compat=[name for name,lb in candidates.items() if lb<=hi_thr]; err=mean_dist(target,library[nearest],held);err0=mean_dist(target,library[full],held)
            blind.append(dict(train=run[1],seed=run[0],true=op,nearest=tag(nearest),nearest_op=nearest[1],sets='|'.join(compat) or 'ABSTAIN',support_mae=dist[nearest][0],held_mae=err[0],held_err_lo=err[1],held_err_hi=err[2],full_baseline=tag(full),full_mae=err0[0],gain_vs_full=err0[0]-err[0],support_best_lower_bounds=json.dumps(candidates)))
    save('hidden_operator.csv',blind);(ROOT/'validation.json').write_text(json.dumps({'endpoints':validation,'threshold_hi':hi_thr,'support_features':support,'held_features':held},indent=2))
    print('threshold',hi_thr)
    for r in blind:print(r['train'],r['true'],r['nearest_op'],r['sets'],round(r['held_mae'],3),round(r['gain_vs_full'],3))
    for train in ['full','mean_kv']:
        for nm in ['K-F','V-F','interaction','KV-F','FAR-F']:
            x=[round(r['mean_mid'],3) for r in frows if r['train']==train and r['label']=='new' and r['cell']=='all' and r['effect']==nm];print(train,nm,x)
        for nm in ['F','K','V','K+V-F']:
            x=[round(r['mae'],3) for r in crows if r['train']==train and r['label']=='new' and r['cell']=='all' and r['predictor']==nm];print(train,nm,x)
if __name__=='__main__':main()
