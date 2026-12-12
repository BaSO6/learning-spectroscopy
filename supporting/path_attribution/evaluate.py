from itertools import product
from scoring import *
def mean(x):return float(np.mean(x))
def ci(v,level=.95):
    a=np.array(v,dtype='f8');idx=np.random.default_rng(821).integers(len(a),size=(24000,len(a)))
    return np.quantile(a[idx].mean(1),[(1-level)/2,1-(1-level)/2]).tolist()
from functools import lru_cache
@lru_cache(maxsize=4)
def signs(n):return np.array(list(product((-1,1),repeat=n)),dtype='i1')
def perm(v):
    a=np.array(v);sw=signs(len(a))
    return mean(abs((sw*a).sum(1))>=abs(a.sum())-1e-10)
def banked(rows):
    return {(r['seed'],r['arch'],r['route'],r['sign'],r['condition']):r for r in rows}
def score(dec,rr,features):
    stats={}
    seeds=sorted({r['seed'] for r in rr})
    for k in features:
        confusion=np.zeros((2,3),int);v=[]
        for seed in seeds:
            hit=[]
            for r in rr:
                if r['seed']!=seed:continue
                truth=PATHS.index(r['route']);pred=dec[r['id']][k]
                confusion[truth,pred if pred>=0 else 2]+=1
                hit.append(.5 if pred<0 else float(pred==truth))
            v.append(mean(hit))
        stats[k]=dict(n=len(rr),correct=int(confusion[0,0]+confusion[1,1]),acc=mean(v),ci=ci(v),p=perm(np.array(v)-.5),
                      by_seed=v,confusion=confusion.tolist())
    return stats
def matching(rows):
    seeds=sorted({r['seed'] for r in rows});g=banked(rows);out=[]
    for arch,s in product(ARCH,(0,1)):
        pairs=[[g[seed,arch,route,s,'intact']['obs'] for route in PATHS] for seed in seeds];res={}
        for k,margin in [('y',.04),('acc',.02)]:
            v=np.array([[a[k] for a in pair] for pair in pairs])
            d=v[:,1]-v[:,0];interval=ci(d[:,-1],.9)
            res[k]=dict(means=v.mean(0).tolist(),mean_diff=d.mean(0).tolist(),ci90=interval,
                equivalent=bool(interval[0]>-margin and interval[1]<margin),mae=mean(abs(d[:,-1])),max_error=float(abs(d[:,-1]).max()),
                paired_inside=int(np.sum(abs(d[:,-1])<=margin)))
        out.append(dict(arch=arch,sign=s,**res))
    return out
def main():
    p=ROOT/'decisions';seal=load(p/'seal.json')
    assert sha(p/'anonymous.json')==seal['predictions'] and sha(p/'known_edit.json')==seal['known_edit'] and sha(ROOT/'forecast/seal.json')==seal['development']
    if not (p/'reveal.json').exists():write(p/'reveal.json',dict(utc=now(),seal=sha(p/'seal.json')))
    dec=load(p/'anonymous.json');ec=load(p/'known_edit.json')
    rows=collect('test',True);seeds=sorted({r['seed'] for r in rows});assert len(seeds)==16
    results={};edit_results={}
    for arch,cond in product(ARCH,CONDS):
        rr=[r for r in rows if r['arch']==arch and r['condition']==cond]
        results[arch+'_'+cond]=score(dec,rr,FEATURES)
        edit_results[arch+'_'+cond]=score(ec,rr,['multi','last'])
    gain=[]
    for arch in ARCH:
        d=results[arch+'_intact'];gain.append(np.array(d['multi']['by_seed'])-d['last']['by_seed'])
    bal=matching(rows);delta=deltas(rows);forecast=load(ROOT/'forecast/interventions.json');fc=[]
    for (arch,cond),a in delta.items():
        yhat=np.array(forecast['changes'][arch+'_'+cond])
        for j,k in enumerate(NAMES):
            v=a[:,:,j];vhat=yhat[:,j];d=v[:,1]-v[:,0];pred=float(vhat[1]-vhat[0])
            errors=v-vhat[None,:];common=v-vhat.mean();gain_mse=mean(common**2)-mean(errors**2)
            fc.append(dict(arch=arch,cond=cond,metric=k,pred=vhat.tolist(),observed=v.mean(0).tolist(),observed_ci=[ci(v[:,i]) for i in (0,1)],
                  diff=mean(d),diff_ci=ci(d),diff_p=perm(d),pred_diff=pred,sign_match=bool(pred*mean(d)>0),
                  mae=[mean(abs(errors[:,i])) for i in (0,1)],MSE_gain=gain_mse,
                  frac_seed_agree=mean(d*pred>0),pass_focus=bool(mean(d)*pred>0 and perm(d)<=.05 and gain_mse>0)))
    focus=forecast['focus'];ff=next(r for r in fc if r['arch']==focus['arch'] and r['cond']==focus['condition'] and r['metric']==NAMES[focus['metric']])
    caps={}
    for arch,route,cond in product(ARCH,PATHS,CONDS):
        z=[r['obs']['acc'][-1] for r in rows if r['arch']==arch and r['route']==route and r['condition']==cond]
        caps[arch+'_'+route+'_'+cond]=mean(z)
    balance_ok=all(r['y']['equivalent'] and r['acc']['equivalent'] for r in bal)
    primary=results['loop_intact']['multi'];interaction=gain[0]-gain[1]
    bysite={}
    for host in HOSTS:
        bysite[host]={a:score(dec,[r for r in rows if r['host']==host and r['condition']=='intact' and r['arch']==a],['multi']) for a in ARCH}
    stats=dict(match=bal,classification=results,condition_classification=edit_results,sites=bysite,caps=caps,forecast=fc,focus=ff,
      matched_performance=balance_ok,task_ok=all(caps[a+'_'+r+'_intact']>=.75 for a,r in product(ARCH,PATHS)),
      primary_detection=bool(primary['p']<=.05 and primary['acc']>.5),depth_metrics=[dict(value=mean(v),ci=ci(v)) for v in (gain[0],gain[1],interaction)])
    write(ROOT/'results.json',stats)
    print('Equivalence',balance_ok,'primary',primary,'interaction',stats['depth_metrics'][-1],'forecast',ff)
if __name__=='__main__':main()
