"""Learn a simple empirical corpus with ordinary SFT on every deployment trajectory."""
import hashlib
import json
import time
import torch
from model import HERE,core,states,responses,checks,pairs,sample_state,subset


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def features(z):
    return torch.cat((z,.20*z.square()),dim=1)


def residual(z,y,divide):
    # Differentiable fixed-budget post hoc prediction within a training episode batch.
    x=features(z).double()
    y=y.reshape(len(z),-1).double()
    loc=x[:divide].mean(0)
    std=x[:divide].std(0).clamp_min(.15)
    x=(x-loc)/std
    ym=y[:divide].mean(0)
    m=x[:divide].T@x[:divide]+.06*divide*torch.eye(x.shape[1],dtype=x.dtype)
    w=torch.linalg.solve(m,x[:divide].T@(y[:divide]-ym))
    return (x[divide:]@w+ym-y[divide:]).reshape(-1,9,4)


def loss_from(z,own,ref,scale,div):
    out=0
    for y in (own,ref):
        r=residual(z,y,div)/scale
        centered=r-r.mean(1,keepdim=True)
        out+=.4*r.square().mean()+.1*centered.square().mean()
    return out


def reference(state):
    with torch.no_grad():
        t,m,_=states(state,"A",None)
        return responses(t,m,state)


def measure(state,ref,scale,weight):
    theta,m,z=states(state,"C",weight)
    own=responses(theta,m,state)
    mid=len(theta)//2
    pred=loss_from(z[:,-1],own,ref,scale,mid)
    acc,ce,nat=checks(theta,state)
    return pred,ce.mean(),nat.mean(),acc.mean()


def main():
    designsets=[pairs(n,s,range(e,e+nep)) for n,s,e,nep in [
        (320,913140,92_100_000,100),(160,914140,92_120_000,40)]]
    dev, val=[sample_state(s) for s in designsets]
    yt,yv=reference(dev),reference(val)
    scale=yt.std(0).clamp_min(.003)
    ones=torch.ones(96)
    with torch.no_grad():
        baseline=measure(val,yv,scale,ones)
        # Training uses the same native/ordinary performance constraints without exposing validation trajectories.
        trainbase=measure(subset(dev,list(range(80))),yt[:80],scale,ones)
    raw=torch.zeros(96,requires_grad=True)
    adam=torch.optim.Adam([raw],lr=.085)
    gen=core.gen(846515)
    trace=[]
    best=None
    t0=time.monotonic()
    for epoch in range(61):
        weights=96*(.025/96+.975*raw.softmax(0))
        if epoch%6==0:
            with torch.no_grad():
                count=core.counts_from_q(weights).float()
                vals=measure(val,yv,scale,count)
                feasible=bool(vals[1]<=baseline[1]+.025 and vals[2]<=baseline[2]+.10)
                trace.append(dict(epoch=epoch,loss=float(vals[0]),task_ce=float(vals[1]),
                    e6_semantic_nll=float(vals[2]),accuracy=float(vals[3]),passes_gate=feasible))
                if feasible and (best is None or float(vals[0])<best[0]):
                    best=(float(vals[0]),epoch,count.clone(),weights.detach().clone())
                print("development",epoch,trace[-1],round(time.monotonic()-t0,1),flush=True)
        if epoch==60: break
        indices=torch.randperm(len(yt),generator=gen)[:64].tolist()
        part=subset(dev,indices)
        theta,m,z=states(part,"C",weights)
        pred=loss_from(z[:,-1],responses(theta,m,part),yt[indices],scale,40)
        _,ce,nat=checks(theta,part)
        # Soft shaping on training draws, hard gates on separate development validation.
        cost=pred+8*torch.relu(ce.mean()-trainbase[1]-.025).square()+.035*torch.relu(nat.mean()-trainbase[2]-.1).square()
        adam.zero_grad()
        cost.backward()
        adam.step()
    assert best is not None
    _,epoch,counts,soft=best
    out=dict(chosen_epoch=epoch,frequencies=counts.long().tolist(),soft_weights=soft.tolist(),
             subjects=[len(yt),len(yv)],scale=scale.tolist(),trace=trace)
    (HERE/"design.json").write_text(json.dumps(out,indent=2))
    files=[HERE/name for name in ("model.py","design.py","export.py","protocol.md","design.json")]
    ancestors=HERE.parents[1]
    files += [ancestors/"semantic_history_e6"/n for n in ("core.py","design.pt")]
    files += [ancestors/"semantic_history_e5/continuous/run.py",ancestors/"semantic_history_e4/observer/shared.py"]
    (HERE/"design-seal.json").write_text(json.dumps({str(p.relative_to(ancestors)):digest(p) for p in files},indent=2))


if __name__=="__main__":
    main()
