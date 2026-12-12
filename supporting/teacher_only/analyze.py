"""Reveal only after predictions were written. All resampling uses complete training-seed blocks."""
import itertools, math
import numpy as np
from readout import *
def m(x):return float(np.mean(x))
def intervals(v):
    a=np.asarray(v,dtype='f8')
    if len(a)==0:return None
    b=np.random.default_rng(5311).integers(len(a),size=(30000,len(a)))
    return np.quantile(a[b].mean(1),[.025,.975]).tolist()
def twosided(v):
    x=np.asarray(v,dtype='f8')
    flips=np.array(list(itertools.product((-1,1),repeat=len(x))))
    return m(abs((flips*x[None,:]).sum(axis=1))>=abs(x.sum())-1e-11)
def hit(p,label):return float(p==label) if p>=0 else .5
def model_summary(rr):
    byseed={}
    for seed in sorted({r['seed'] for r in rr}):
        er=[r for r in rr if r['seed']==seed]
        assert len(er)==2
        x0,x1=sorted(er,key=lambda r:r['label'])
        byseed[seed]=dict(effect=(np.array(x1['curve'])-x0['curve']).tolist(),near_effect=(np.array(x1['near_curve'])-x0['near_curve']).tolist(),
                          last=m([hit(e['last'],e['label']) for e in er]),all=m([hit(e['all'],e['label']) for e in er]))
    sm={}
    for method in ('all','last'):
        acc=[r[method] for r in byseed.values()]
        sm[method]=dict(n=len(rr),correct=sum(r[method]==r['label'] for r in rr),abstain=sum(r[method]<0 for r in rr),acc=m(acc),ci=intervals(acc),p=twosided(np.array(acc)-.5),
                        confusion=[[sum(r['label']==j and r[method]==k for r in rr) for k in (0,1,-1)] for j in (0,1)])
    effects=np.array([r['effect'] for r in byseed.values()]);gain=[r['all']-r['last'] for r in byseed.values()]
    sm.update(blocks=byseed,effect=effects.mean(0).tolist(),effect_ci=[intervals(col) for col in effects.T],
              mean_effect_p=twosided(effects.mean(1)),same_direction=int((effects[:,-1]>0).sum()),
              near_effect=np.mean([x['near_effect'] for x in byseed.values()],0).tolist(),
              depth_gain=m(gain),depth_gain_ci=intervals(gain),
              correct_by_label=[m([r['accuracy'][-1] for r in rr if r['label']==k]) for k in (0,1)],
              base_accuracy=m([r['base_acc'][-1] for r in rr]),free_valid=m([r['valid'][-1] for r in rr]))
    return sm
def main():
    pred=ROOT/'predictions';seal=load(pred/'seal.json');assert all(sha(ROOT/path)==digest for path,digest in seal['sha256'].items())
    # This event precedes loading or joining any confirmation label.
    if not (pred/'reveal.json').exists():write(pred/'reveal.json',dict(utc=timestamp(),prediction_sha=sha(pred/'blind.json')))
    lab={k:v for h in HOSTS for k,v in load(ROOT/h/'private/key.json').items()};reg=registry()
    blind=load(pred/'blind.json');features=prepare(reg,True)
    evaluated=[]
    for r in reg:
        if r['split']!='far':continue
        f=features[r['id']]
        er=dict(**r,**blind[r['id']],label=lab[r['id']],accuracy=f['far']['accuracy'],base_acc=f['far']['base_acc'],valid=f['far']['valid'],near_curve=f['near']['curve'])
        evaluated.append(er)
    summary={}
    for arm in ARMS:
        a={arch:model_summary([r for r in evaluated if r['arm']==arm and r['arch']==arch]) for arch in ARCHS}
        blocks=[a[k]['blocks'] for k in ARCHS];diff=[(blocks[0][s]['all']-blocks[0][s]['last'])-(blocks[1][s]['all']-blocks[1][s]['last']) for s in blocks[0]]
        a['interaction']=dict(gain=m(diff),ci=intervals(diff));summary[arm]=a
    teacher=[]
    for h in HOSTS:
        source=ROOT/h
        for seed in sorted({r['seed'] for r in reg if r['host']==h and r['split']=='far'}):
            path=source/'readouts';ij=identifiers(load(source/'far.json'))
            base=scores(path/f'base_{seed}_far.npz',ij)
            ss=[scores(path/f'teacher{k}_{seed}_far.npz',ij) for k in (0,1)]
            teacher.append(dict(seed=seed,host=h,absolute=[v[0].tolist() for v in ss],corrected=[(v[0]-base[0]).tolist() for v in ss],accuracy=[v[1].tolist() for v in ss]))
    t=summary['teacher'];gates=dict(teachers=sum(x['corrected'][0][-1]<0<x['corrected'][1][-1] for x in teacher)>=10,
          explicit=all(summary['explicit'][k]['all']['acc']>=.75 for k in ARCHS),
          null=all(summary['null'][k]['all']['p']>.05 for k in ARCHS),
          task=all(min(t[k]['correct_by_label'])>=.75 and abs(np.diff(t[k]['correct_by_label'])[0])<=.05 and t[k]['base_accuracy']-m(t[k]['correct_by_label'])<=.05 for k in ARCHS))
    signal=bool(t['loop']['all']['p']<=.05 and t['loop']['all']['acc']>.5 and np.mean(t['loop']['effect'])>0)
    depth=bool(t['loop']['depth_gain_ci'][0]>0 and t['interaction']['ci'][0]>0)
    write(ROOT/'endpoints.json',evaluated);write(ROOT/'teachers.json',teacher);write(ROOT/'results.json',dict(arms=summary,gates={k:bool(v) for k,v in gates.items()},primary_signal=signal,primary_with_gates=bool(signal and all(gates.values())),loop_extra_depth=depth))
    for arm in ARMS:print(arm,[(k,summary[arm][k]['last']['correct'],summary[arm][k]['all']['correct'],round(summary[arm][k]['all']['p'],4),np.round(summary[arm][k]['effect'],3)) for k in ARCHS],flush=True)
    print(gates,signal,depth)
if __name__=='__main__':main()
