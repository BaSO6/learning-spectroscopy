"""Double-precision autograd replay of matched histories and their nine interventions."""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
HERE=Path(__file__).resolve().parent
MAIN=HERE.parent/"main"
sys.path.insert(0,str(HERE.parents[1]/"semantic_history_e6"))
import core

def forward(theta,x):
    h=(x @ theta[:,:24].reshape(-1,4,6).transpose(1,2)+theta[:,None,24:28]).tanh()
    return (h*theta[:,None,28:]).sum(-1),h


def gradient(theta,loss):
    return torch.autograd.grad(loss.sum(),theta,retain_graph=True)[0].detach()


def controlled_update(theta,memory,x,beta,a,family):
    y=(torch.arange(x.shape[-2])//2%2).to(theta)
    sign=2*y-1
    margin,_=forward(theta,x)
    with torch.no_grad():
        difficulty=-margin*sign
        scale=.6+.8*beta[:,0,None]
        linear=1+.65*a*scale*sign
        smooth=F.softmax(2.5*a*scale*difficulty.tanh()+.55*(beta[:,1,None]-.5)*sign,dim=1)*len(y)
        mask=.06+(difficulty > -.8+1.8*a*scale).double()
        weights=torch.where(family[:,None]==1,smooth,linear)
        weights=torch.where(family[:,None]==2,mask/mask.mean(1,keepdim=True),weights)
    ce=F.binary_cross_entropy_with_logits(margin,y.expand_as(margin),reduction="none")
    grad=gradient(theta,(weights*ce).mean(1))
    proposal=(.7*grad+.3*memory)/(.22+memory.abs().sqrt())
    bound=.16+.65*(a+1)/2
    return torch.where(family[:,None]==3,bound*(proposal/bound).tanh(),grad)


def task_view(x,task):
    result=x.clone()
    k1=task==1
    k2=task==2
    result[k1,:,0]+=.85*x[k1,:,2]+.30*x[k1,:,4]
    result[k2,:,0]+=1.05*(x[k2,:,2]*x[k2,:,3]).tanh()+.50*x[k2,:,4]
    result[k2,:,3]+=.35*x[k2,:,1].abs()
    return result


def main():
    torch.set_num_threads(1)
    data=np.load(MAIN/"test.npz")
    freq=torch.tensor(json.loads((MAIN/"design.json").read_text())["frequencies"])
    probes=core.old.probes().double()
    audit=core.old.shared.make_batch(34020383)["x"].double()
    pairs=set(zip(sorted(set(data["seed"])),sorted(set(data["episode"]))[:8]))
    normal=core.make_normal()
    observed=core.make_questions()[:2]
    largest={}
    n=0
    def compare(key,pred,x):
        err=float((pred.detach().cpu()-torch.from_numpy(x).double()).abs().max())
        largest[key]=max(largest.get(key,0.),err)
    for arm in ("A","B","C"):
        idx=[i for i,(s,e,a) in enumerate(zip(data["seed"],data["episode"],data["arm"])) if (s,e) in pairs and a==arm]
        n+=len(idx)
        seeds=data["seed"][idx].tolist();eps=data["episode"][idx].tolist()
        family=torch.tensor(data["family"][idx]);task=torch.tensor(data["task"][idx])
        theta=torch.stack([core.initial(i,e) for i,e in zip(seeds,eps)]).double()
        unique,inv=np.unique(eps,return_inverse=True)
        bank=core.bank(unique.tolist())[:,inv].double()
        beta=torch.stack([torch.rand(3,generator=core.gen(e*379+13411)) for e in eps]).double()
        controls=torch.stack([torch.rand(4,generator=core.gen(e*757+6741))*1.8-.9 for e in eps]).double()
        x,y=normal if arm=="A" else observed
        if arm=="C":
            x=x.repeat_interleave(freq,0); y=y.repeat_interleave(freq)
        for _ in range(4):
            theta=theta.detach().requires_grad_()
            z,_=forward(theta,x.double())
            loss=F.binary_cross_entropy_with_logits(z,y.double().expand_as(z),reduction="none").mean(1)
            theta=theta-.28*gradient(theta,loss)
        m=torch.zeros_like(theta)
        for t in range(len(bank)):
            theta=theta.detach().requires_grad_()
            x=task_view(bank[t],task);y=(torch.arange(x.shape[1])//2%2).double()
            z,h=forward(theta,x);ce=F.binary_cross_entropy_with_logits(z,y.expand_as(z),reduction="none")
            energy=h.square().sum(-1).mean(1)
            if t<4:
                weight=1+1.6*(beta[:,2,None]-.5)*(2*y-1)
                dist=(h[:,0::2]-h[:,1::2]).square().sum(-1).mean(1)
                loss=(ce*weight).mean(1)+.5*beta[:,0]*dist+.5*beta[:,1]*energy
                update= .35*gradient(theta,loss)+.20*controlled_update(theta,m,x,beta,controls[:,t,None],family)
            else:
                update=.08*gradient(theta,ce.mean(1)+.1*energy)
            theta=theta.detach()-update
            m=.96*m+.04*update/(.35 if t<4 else .08)
            if t in [3,35,67]:
                compare("history",forward(theta,probes[:8])[0],data["history"][idx,[3,35,67].index(t)])
        compare("theta",theta,data["theta"][idx]);compare("memory",m,data["memory"][idx])
        compare("z24",forward(theta,probes[:24])[0],data["z24"][idx])
        responses=[]
        theta=theta.detach().requires_grad_()
        for a in data["actions"]:
            action=torch.full((len(idx),1),float(a),dtype=torch.float64)
            theta_plus=theta-.40*controlled_update(theta,m,audit,beta,action,family)
            responses.append(forward(theta_plus,probes[:4])[0]-forward(theta,probes[:4])[0])
        compare("curve",torch.stack(responses,1),data["curve"][idx])
    assert n==288 and max(largest.values())<.0001,largest
    output=dict(histories=n,interventions=n*9,future_outputs=n*9*4,largest_abs=largest)
    (HERE/"replay.json").write_text(json.dumps(output,indent=2))
    print(output)


if __name__=="__main__":
    main()
