"""Equal-cost retrospective replay of three selection policies, using the same Top-5 interface."""
from collections import Counter,defaultdict
import numpy as np
from estimate import ROOT,HERE,CONFIG,load,write,read_effects,cells,design,stable_r2,membership
from audit import classify

MENU=(1,3,5,7,9,11,15,19)
LENGTHS=tuple(range(38,46))
REPEATS=np.array([2,2,2,1,1,2,1,2])
assert np.sum(REPEATS)==13


def fit(rows):
    x,y,coverage=design(rows)
    s=np.maximum(0,(x*y[:,0]).sum(1)/np.maximum(1e-24,(x*x).sum(1)))
    scores=stable_r2(y,(s[:,None]*x)[:,:,None])
    return coverage,s,scores


def choose(rows):
    _,s,scores=fit(rows)
    def objectives(ix):
        v=[]; floor=[]
        for d in MENU:
            x=membership(LENGTHS,d)[ix]
            x=(x-np.average(x,axis=1,weights=REPEATS)[:,None])*s[ix,None]
            v.append(float(np.average(x.var(0),weights=REPEATS)))
            minima=[((x[i+1:]-x[i])**2@REPEATS).min()/REPEATS.sum() for i in range(len(ix)-1)]
            floor.append(float(min(minima)) if minima else 0.)
        return np.array(v),np.array(floor)
    pool=np.flatnonzero(scores.max()-scores<=1e-10)
    v,h=objectives(pool)
    if len(pool)==1 or max(v)<=1e-15:
        pool=np.flatnonzero(scores>=np.sort(scores)[-12]-1e-10)
        v,h=objectives(pool)
    highest=np.flatnonzero(h>=h.max()-1e-15)
    best=int(highest[np.argmax(v[highest])])
    return {"variance":MENU[int(np.argmax(v))],"maximin":MENU[best],"fixed":5},len(pool),float(h.max())


def judge(train,test):
    cov,s,scores=fit(train)
    ix=np.flatnonzero(scores.max()-scores<=1e-10)
    x,y,valid=design(test)
    perf=stable_r2(y,(s[ix,None]*x[ix])[:,:,None])
    ok=cov and valid and np.min(s[ix])>0 and perf is not None and perf.min()>=.10
    return dict(accepted=bool(ok),configs=CONFIG[ix].tolist(),min_r2=float(perf.min()) if perf is not None else None)


def main():
    meta=load(ROOT/"channel_audit/fixture_hashes.json")
    index={(c["split"],c["n"],c["d"]):i for i,c in enumerate(meta)}
    old=load(ROOT/"budget_pilot/query_plan.json")
    truth=load(ROOT/"position_confirmation/sealed_manifest.json")["truth"]
    report={}; totals=defaultdict(Counter)
    for row in truth:
        uid=row["endpoint"]
        with np.load(ROOT/"channel_audit/records"/f"{uid}.npz") as f:
            bank=f["prob"]
        def observe(plan):
            arr=np.stack([bank[index["fit" if sp=="supp" else sp,n,d],:,:,t] for sp,n,d,t in plan])
            ids=np.argsort(-arr,axis=-1,kind="stable")[...,:5]
            return cells(plan,read_effects(ids,np.take_along_axis(arr,ids,axis=-1),"top5p"))
        initial=observe([(r["split"],r["n"],r["d"],r["source"]) for r in old if r["split"]=="fit"])
        choices,shortlist,worst=choose(initial)
        fitted={}
        for name,d in choices.items():
            extra=[("supp",n,d,t) for n,nrep in zip(LENGTHS,REPEATS) for t in range(nrep)]
            fitted[name]=initial+observe(extra)
        held=observe([(r["split"],r["n"],r["d"],r["source"]) for r in old if r["split"]=="test"])
        gold=[row["spans"][0],row["window"],row["phase"]] if row["mode"] not in ("full","irregular") else None
        record={}
        for name,tr in fitted.items():
            res=judge(tr,held)
            outcome=classify(res,gold)
            totals[name][outcome]+=1
            record[name]=dict(d=choices[name],outcome=outcome,**res)
        report[uid]=dict(shortlist=shortlist,max_worst_pair=worst,decisions=record)
    write(HERE/"selection.json",dict(tallies=totals,rows=report))


if __name__=="__main__":
    main()
