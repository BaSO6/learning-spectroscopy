"""Exact template cover and noise-screened, equal-cost two-distance archive replay."""
from collections import Counter,defaultdict
from itertools import combinations
from scipy.optimize import Bounds, LinearConstraint, milp
from pathlib import Path
import json,math,sys
import numpy as np

HERE=Path(__file__).resolve().parent; ROOT=HERE.parent
sys.path.insert(0,str(ROOT/"inverse_observability"))
from estimate import CONFIG,membership,read_effects,cells,design
from selection import fit,judge
from audit import classify
from estimate import load,write


def integers(d):
    x=membership(range(38,46),d).astype(int)
    return 8*x-x.sum(1,keepdims=True)


def stats(table):
    scale=np.maximum(1,np.gcd.reduce(abs(table),axis=1))
    _,counts=np.unique(table//scale[:,None],axis=0,return_counts=True)
    residual=float(np.sum(counts*np.log2(counts))/len(CONFIG))
    return dict(classes=len(counts),singletons=int(sum(counts==1)),largest=int(counts.max()),
                histogram=dict(Counter(map(int,counts))),residual_bits=residual,
                observed_bits=math.log2(len(CONFIG))-residual)


def ideal():
    base=(3,7,11,15,19); menu=sorted(set(range(1,22))-set(base))
    a=np.hstack([integers(d) for d in base])
    scale=np.gcd.reduce(abs(a),axis=1)
    assert scale.min()>0
    ix=defaultdict(list)
    for i,v in enumerate(a//scale[:,None]):ix[tuple(v)].append(i)
    pairs=np.array([pair for values in ix.values() for pair in combinations(values,2)])
    i,j=pairs.T
    masks={}
    for d in menu:
        z=integers(d)
        diff=np.any(z[i]*scale[j,None]!=z[j]*scale[i,None],axis=1)
        masks[d]=sum(1<<k for k,v in enumerate(diff) if v)
    best=[]
    for cost in range(len(menu)+1):
        best_count=-1; chosen=None; ties=0
        for ds in combinations(menu,cost):
            m=0
            for d in ds:m|=masks[d]
            count=m.bit_count()
            if count>best_count:best_count=count;chosen=ds;ties=1
            elif count==best_count:ties+=1
        tab=np.hstack([a]+[integers(d) for d in chosen])
        best.append(dict(cost=48*cost,extra=chosen,pairs_split=best_count,optimal_sets=ties,**stats(tab)))
        if best_count==len(pairs):break
    extended=sorted(set(range(29))-set(base))
    covers=[]
    for d in extended:
        z=integers(d)
        covers.append(np.any(z[i]*scale[j,None]!=z[j]*scale[i,None],axis=1))
    matrix=np.array(covers).T.astype(float)
    sol=milp(np.ones(len(extended)),integrality=np.ones(len(extended)),bounds=Bounds(0,1),
             constraints=LinearConstraint(matrix,1,np.inf),options={"mip_rel_gap":0})
    assert sol.success and np.all((matrix*np.rint(sol.x)).sum(1)>=1)
    selected=[d for d,x in zip(extended,sol.x) if x>.5]
    full=stats(np.hstack([a]+[integers(d) for d in selected]))
    assert full["classes"]==len(CONFIG)
    return dict(base_pairs=len(pairs),best=best,uniform_prior_bits=math.log2(len(CONFIG)),
                minimum_full_cover=dict(menu=extended,selected=selected,extra_queries=48*len(selected),
                    solver_lower_bound=float(sol.mip_dual_bound),mip_gap=float(sol.mip_gap),**full),
                plus_d5=stats(np.hstack([a,integers(5)])))


MENU=(1,3,5,7,9,11,15,19)
NS=tuple(range(38,46))


def response(raw):
    order=np.argsort(-raw,axis=-1,kind="stable")[...,:5]; p=np.take_along_axis(raw,order,-1)
    lo=read_effects(order,p,"top5p")
    # Conservative upper TV bound from visible common probability mass.
    same=order[:,:,:1,:,None]==order[:,:,1:,None,:]
    shared=np.where(same,np.minimum(p[:,:,:1,:,None],p[:,:,1:,None,:]),0).sum((-2,-1))
    hi=np.clip(1-shared,0,1)
    return lo,hi


def rms(v):return float(np.sqrt(np.mean(np.square(v))))


def replay():
    idx={(v["split"],v["n"],v["d"]):i for i,v in enumerate(load(ROOT/"channel_audit/fixture_hashes.json"))}
    truth=load(ROOT/"position_confirmation/sealed_manifest.json")["truth"]
    tests=[("test",r["n"],r["d"],r["source"]) for r in load(ROOT/"budget_pilot/query_plan.json") if r["split"]=="test"]
    def grid(ds,trials):return [("fit",n,d,t) for n in NS for d in ds for t in trials]
    initial=grid((3,7,11,15,19),range(32,36))
    totals=defaultdict(Counter); endpoints=[]
    for row in truth:
        uid=row["endpoint"]
        with np.load(ROOT/"channel_audit/records"/f"{uid}.npz") as f:
            bank=f["prob"]
        def observe(plan):
            rs=np.stack([bank[idx[s,n,d],:,:,t] for s,n,d,t in plan])
            lo,hi=response(rs)
            return cells(plan,lo),cells(plan,hi)
        fi,upper=observe(initial); _,s,scores=fit(fi)
        group=np.flatnonzero(scores.max()-scores<=1e-10)
        if len(group)<2:group=np.flatnonzero(scores>=np.sort(scores)[-12]-1e-10)
        a,y,_=design(fi)
        # Calibration scales only. Evaluating midpoint differences under a conservative
        # censoring radius can reject resolvable effects; this is no confidence guarantee.
        miss=rms((y[:,0]-a[scores.argmax()]*s[scores.argmax()])/2)
        half0,_=observe([r for r in initial if r[-1]<34])
        half1,_=observe([r for r in initial if r[-1]>=34])
        h0,h1=design(half0)[1],design(half1)[1]
        split_noise=rms((h0-h1)/np.sqrt(8)) if h0.shape==h1.shape and len(h0) else 1.
        widths=[b[5]/a0[4]-a0[5]/b[4] for a0,b in zip(fi,upper) if a0[4]>0 and b[4]>0]
        radius=.5*float(np.median(widths)) if widths else float("inf")
        left,right=np.triu_indices(len(group),1)
        sep={}
        for d in MENU:
            z=membership(NS,d)[group]; z=(z-z.mean(1,keepdims=True))*s[group,None]
            sep[d]=((z[left]-z[right])**2).mean(1)
        chosen={}
        coverage={}
        for name,sets in (("one",[(d,) for d in MENU]),("two",list(combinations(MENU,2)))):
            def quality(ds):
                x=np.stack([sep[d] for d in ds])
                # A pair is covered by at least one measured distance. Repetition
                # budgets enter the sampling part, not model bias or censoring.
                rep=6//len(ds)
                threshold_d=2*(radius+max(miss,split_noise*np.sqrt(4/rep)))
                return (int((np.sqrt(x.max(0))>threshold_d).sum()),int((x.max(0)>1e-12).sum()),float(x.mean()))
            chosen[name]=max(sets,key=quality)
            coverage[name]=quality(chosen[name])
        chosen["fixed"]=(5,)
        development={}
        for name,ds in chosen.items():
            extra=grid(ds,range(6//len(ds))); q,_=observe(extra)
            development[name]=fi+[(("supp",)+r[1:]) for r in q]
            assert 6*(len(initial)+len(extra)+len(tests))==1968
        test,_=observe(tests)
        g=[row["spans"][0],row["window"],row["phase"]] if row["mode"] not in ("full","irregular") else None
        decisions={}
        for name,tr in development.items():
            res=judge(tr,test); outcome=classify(res,g);total=totals[name];total[outcome]+=1
            decisions[name]=dict(outcome=outcome,**res)
        endpoints.append(dict(uid=uid,pool=len(group),censoring_radius=radius,split_noise=split_noise,fit_misfit=miss,
                              chosen=chosen,coverage=coverage,decisions=decisions))
    return dict(tallies=totals,endpoints=endpoints)


if __name__=="__main__":
    write(HERE/"cover.json",dict(ideal=ideal(),archive=replay()))
