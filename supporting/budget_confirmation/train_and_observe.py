"""Train 10 sealed endpoints and evaluate only the 1,920 literal inputs in the frozen plan."""
import collections
import gzip
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from position_builder import new_model
from reference.cases import training
from fixture import fixture

HERE=Path(__file__).resolve().parent


def make_inputs(plan):
    groups=collections.defaultdict(list)
    for i,r in enumerate(plan):
        groups[r['n'],r['d']].append((i,r['source'],r['split']))
    by_group=[]
    ledger=[]
    for (n,d),tuples in groups.items():
        all_x,_=fixture(n,d)
        all_x=all_x.reshape(2,3,48,n+2,4)
        ix=[v[0] for v in tuples]; trial=[v[1] for v in tuples]
        batch=all_x[:,:,trial].transpose(2,0,1,3,4).copy()
        for i,(_,t,split) in enumerate(tuples):
            for q in range(2):
                for e in range(3):
                    item=batch[i,q,e]
                    sha=hashlib.sha256(item.astype('<i8').tobytes()).hexdigest()
                    ledger.append([split,n,d,t,q,e,sha])
        by_group.append((ix,torch.as_tensor(batch.reshape(-1,n+2,4),device='cuda')))
    assert len(set(row[-1] for row in ledger))==len(ledger)==1920
    with gzip.open(HERE/'input_ledger.jsonl.gz','wt') as f:
        for row in ledger:
            f.write(json.dumps(row,separators=(',',':'))+'\n')
    return by_group


@torch.inference_mode()
def observe(net,groups,name):
    net.eval()
    ids=np.empty((320,2,3,5),dtype=np.uint8)
    val=np.empty(ids.shape,dtype=np.float32)
    calls=0
    for indices,x in groups:
        # Only five probabilities and the first output ID leave this observer.
        p=net(x).float().softmax(-1).cpu().numpy().reshape(len(indices),2,3,16)
        chosen=np.argsort(-p,axis=-1,kind='stable')[...,:5]
        val[indices]=np.take_along_axis(p,chosen,axis=-1)
        ids[indices]=chosen
        calls+=len(x)
    assert calls==1920
    np.savez_compressed(HERE/'observations'/f'{name}-top5.npz',ids=ids,probability=val)
    np.savez_compressed(HERE/'observations'/f'{name}-greedy.npz',token=ids[...,0].copy())
    return calls


def main():
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('high')
    for sub in ('observations','checkpoints'):
        (HERE/sub).mkdir(exist_ok=True)
    plan=json.loads((HERE/'query_plan.json').read_text())
    groups=make_inputs(plan)
    manifest=json.loads((HERE/'sealed_manifest.json').read_text())
    result=[]
    for seed in (13477,15493):
        rng=np.random.default_rng(seed+11500)
        batches=[tuple(torch.as_tensor(a,device='cuda') for a in training(rng,80)) for _ in range(640)]
        for row in [r for r in manifest['truth'] if r['seed']==seed]:
            name=row['endpoint'];start=time.monotonic()
            torch.manual_seed(seed)
            net=new_model(row)
            opt=torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.005,fused=True)
            history=[];losses=[];accuracies=[]
            for i,(x,y) in enumerate(batches):
                opt.param_groups[0]['lr']=.0015*min(1.,(i+1)/20)*(.25+.75*(1+np.cos(np.pi*i/640))*.5)
                opt.zero_grad(set_to_none=True)
                pred=net(x)
                loss=F.cross_entropy(pred,y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
                opt.step()
                losses.append(loss.detach())
                accuracies.append((pred.detach().argmax(-1)==y).float().mean())
                if (i+1)%80==0:
                    history.append([i+1,float(torch.stack(losses).mean()),float(torch.stack(accuracies).mean())])
                    losses=[];accuracies=[]
            calls=observe(net,groups,name)
            torch.save(dict(model=net.state_dict(),history=history),HERE/'checkpoints'/f'{name}.pt')
            outcome=dict(endpoint=name,fit_calls=1200,held_calls=720,shared_calls=calls,
                         final_train_loss=history[-1][1],seconds=time.monotonic()-start)
            print(name,round(outcome['seconds'],1),f'queries={calls}',flush=True)
            result.append(outcome)
    (HERE/'run_metadata.json').write_text(json.dumps(dict(gpu=torch.cuda.get_device_name(0),torch=torch.__version__,
        numpy=np.__version__,device=os.environ.get('CUDA_VISIBLE_DEVICES'),runs=result),indent=2))


if __name__=='__main__':
    main()
