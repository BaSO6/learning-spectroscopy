"""Reverse dose/time order with fixed per-domain input opportunities and black-box endpoints."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'training_lab'))
from experiment import Loop, MAPS, ops, state_train, predict, bounds

SEEDS=(11009,11027,11047,11057,11071,11087)
BUDGET=480


def assignments(seed):
    rng=np.random.default_rng(77834+seed)
    domains=rng.permutation(8)
    doses=np.zeros(8,dtype=int)
    late=np.zeros(8,dtype=bool)
    for j,dose in enumerate((0,8,32,96)):
        a,b=domains[j*2:j*2+2]
        doses[[a,b]]=dose
        late[b]=True
    return doses,late


def tape(seed,concentrated):
    # Domain/input count is exact in both halves. The OP/ECHO flag assigns the treatment.
    rng=np.random.default_rng(37504+seed)
    doses,late=assignments(seed)
    private=[]
    for half in (0,1):
        rows=[]
        for d in range(8):
            dose=int(doses[d]) if late[d]==half else 0
            if not concentrated: dose=int(doses[d])//2
            for val in range(8):
                ranks=rng.permutation(120)
                rows.extend((d,val,int(rank>=dose)) for rank in ranks)
        arr=np.array(rows)
        private.append(arr[rng.permutation(len(arr))].reshape(240,32,3))
    private=np.concatenate(private)
    batches=[]
    for step in range(BUDGET):
        rng=np.random.default_rng([seed,24287,step])
        group,value,echo=private[step].T
        xp,yp=ops(group,-1,value,echo=echo.astype(bool))
        xl,yl=state_train(rng,32)
        xpub,ypub=ops(rng.integers(8,12,size=16),-1,rng.integers(8,size=16))
        x=np.concatenate([xl,xpub,xp]);y=np.concatenate([yl,ypub,yp])
        batches.append((torch.tensor(x,device='cuda'),torch.tensor(y,device='cuda')))
    return batches


def summarize(net):
    output=[]
    for dom in range(8):
        x,labels=ops(np.full(8,dom),-1,np.arange(8))
        probabilities=predict(net,x)
        p=bounds(probabilities,labels)
        # Save API-visible scores as acquired, plus interval and simple direct accuracy.
        order=np.argsort(-probabilities,axis=1)[:,:20]
        visible=np.take_along_axis(probabilities,order,axis=1)
        output.append(dict(domain=dom,interval=p.mean(axis=0).tolist(),
                           top20_ids=order.tolist(),top20_p=visible.tolist(),
                           accuracy=float(np.mean(labels==order[:,0]))))
    return output


def score(summaries,doses,late):
    intervals=np.array([r['interval'] for r in summaries]);mid=intervals.mean(axis=1)
    assigned=np.empty(8,dtype=int)
    assigned[np.argsort(mid)]=np.repeat([0,8,32,96],2)
    ranked=0;eligible=0;amb=0
    for i in range(8):
        for j in range(8):
            if doses[i]<doses[j]:
                eligible+=1
                ranked+=int(intervals[i,1]<intervals[j,0])
                amb+=int(intervals[i,1]>=intervals[j,0] and intervals[j,1]>=intervals[i,0])
    temporal=[]
    for dose in (8,32,96):
        i=np.flatnonzero((doses==dose)&~late)[0]; j=np.flatnonzero((doses==dose)&late)[0]
        temporal.append(1 if intervals[j,0]>intervals[i,1] else -1 if intervals[i,0]>intervals[j,1] else 0)
    return dict(assigned=assigned.tolist(),exact=int(np.sum(assigned==doses)),
                ordered=ranked,comparisons=eligible,ambiguous=amb,within_dose_timing=temporal)


def main():
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);args=p.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1);torch.set_float32_matmul_precision('high')
    for seed in SEEDS:
        dose,late=assignments(seed)
        for timing in ('uniform','concentrated'):
            batches=tape(seed,timing=='concentrated')
            for lr in (.0015,.00075):
                out=args.out/f'{seed}-{timing}-{lr}'
                torch.manual_seed(seed);model=Loop().cuda();opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=.02,fused=True)
                model.train()
                for x,y in batches:
                    opt.zero_grad(set_to_none=True);loss=F.cross_entropy(model(x),y)
                    loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
                model.eval();stats=summarize(model)
                summary=score(stats,dose,late)
                torch.save(model.state_dict(),Path(str(out)+'.pt'))
                Path(str(out)+'.json').write_text(json.dumps(dict(seed=seed,timing=timing,lr=lr,
                    dose=dose.tolist(),late=late.tolist(),probes=stats,**summary)))
                print(seed,timing,lr,summary,flush=True)
            del batches


if __name__=='__main__':main()
