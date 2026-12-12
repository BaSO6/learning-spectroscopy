"""Recompute restricted decisions with explicit finite sums and verify input accounting."""
from collections import Counter
import hashlib
import numpy as np
from estimate import CHANNELS, CONFIG, HERE, cells, design, load, read_effects, write


def main():
    blocks=[load(HERE/f"inputs_{s}.json") for s in (64019,71023,83047)]
    assert blocks[0]==blocks[1]==blocks[2]
    plan=blocks[0]["plan"]
    stage=Counter(row[0] for row in plan)
    assert stage==dict(fit=200,supp=13,near=60,far=60)
    assert len(set(blocks[0]["hashes"]))==len(blocks[0]["hashes"])==1998
    decisions=load(HERE/"restricted_decisions.json")
    assert len(decisions)==12
    assert hashlib.sha256((HERE/"restricted_decisions.json").read_bytes()).hexdigest()==(HERE/"restricted_decisions.sha256").read_text().strip()
    checked=0
    error=0.
    for uid in decisions:
        with np.load(HERE/"restricted"/f"{uid}.npz") as obs:
            a,b=obs["ids"],obs["prob"]
        for ch in (*CHANNELS,"top5_vector"):
            vec=ch=="top5_vector"
            data=cells(plan,read_effects(a,b,"top5p" if vec else ch))
            x,y,good=design([r for r in data if r[0] in ("fit","supp")],vec)
            ref=decisions[uid][ch]
            if not good or np.sum(y*y)<=1e-24:
                assert not ref["accepted"] and not ref["configs"]
                checked+=1
                continue
            dot=np.einsum("an,nk->ak",x,y,optimize=False)
            slope=dot/np.maximum(np.sum(x*x,axis=1)[:,None],1e-24)
            if not vec:
                slope=np.maximum(slope,0)
            loss=np.sum((y[None,:,:]-x[:,:,None]*slope[:,None,:])**2,axis=(1,2))
            wins=np.flatnonzero((loss-loss.min())/np.sum(y*y)<=1e-10)
            assert CONFIG[wins].tolist()==ref["configs"]
            keep=np.all(np.linalg.norm(slope[wins],axis=1)>0)
            for section in (("near","far"),("near",),("far",)):
                xx,yy,ok=design([r for r in data if r[0] in section],vec)
                p=xx[wins,:,None]*slope[wins,None,:]
                norm=np.sum(yy*yy)
                if norm<=1e-24:
                    assert ref["far"]["+".join(section)] is None
                    keep=False
                    continue
                r2=float(np.min(np.sum(p*(2*yy-p),axis=(1,2))/norm))
                expected=ref["far"]["+".join(section)]
                delta=abs(expected-r2)
                assert np.isfinite(delta) and np.isclose(r2,expected,atol=1e-10,rtol=1e-10)
                error=max(error,delta)
                keep=keep and ok and (r2>=.10 if len(section)==2 else r2>0)
            assert bool(keep)==ref["accepted"]
            checked+=1
    write(HERE/"verification.json",dict(per_endpoint=1998,unique_inputs_per_endpoint=1998,
          fresh_endpoints=12,new_evaluated_rows=1998*12,archival_additional_rows=0,
          refit_channel_decisions=checked,maximum_absolute_r2_discrepancy=error,
          seed_panels_use_identical_inputs=True))


if __name__=="__main__":
    main()
