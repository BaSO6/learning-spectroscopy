"""Builder reads the sealed geometry. Anonymous CSVs are the only estimator input."""
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from reference.cases import training
from reference.model import Core, MemoryModel, HEADS, DIM, WIDTH
from reference.measure import fixture, eval_cell, TRAIN_N, TRAIN_D, TEST_N, TEST_D


class HiddenCore(Core):
    def __init__(self, config):
        super().__init__('full')
        self.config=config
        self.layout_cache={}
        if config['mode']=='gated':
            self.gate=nn.Parameter(torch.zeros(HEADS,DIM))

    def layout(self,length,device):
        if length in self.layout_cache:
            return self.layout_cache[length]
        start=-self.config['phase']
        spans=self.config['spans']
        groups=[]
        while start+spans[len(groups)%len(spans)]<=length:
            end=start+spans[len(groups)%len(spans)]
            groups.append(list(range(max(start,0),end)))
            start=end
        ends=torch.tensor([g[-1] for g in groups],device=device)
        width=max(len(g) for g in groups)
        valid=torch.tensor([[i<len(g) for i in range(width)] for g in groups],device=device)
        items=torch.tensor([g+[0]*(width-len(g)) for g in groups],device=device)
        owner=torch.full((length,),length+10000,device=device)
        for g in groups:
            owner[g[0]:g[-1]+1]=g[-1]
        self.layout_cache[length]=(ends,items,valid,owner)
        return self.layout_cache[length]

    def read(self,q,k,v,qpos):
        mode=self.config['mode']
        if mode=='full':
            return super().read(q,k,v,qpos)
        b,h,l,_=k.shape
        device=k.device
        ends,idx,valid,owner=self.layout(l,device)
        pos=torch.arange(l,device=device)
        relative=pos[None,:]-qpos[:,None]
        boundary=qpos[:,None]-self.config['window']
        old=ends[None,:]<=boundary
        recent=(relative<=0)&(owner[None,:]>boundary)
        kb,vb=k[:,:,idx,:],v[:,:,idx,:]
        if mode=='gated':
            gate=(kb*self.gate[None,:,None,None,:]).sum(-1)/math.sqrt(DIM)
            weights=gate.masked_fill(~valid,-torch.inf).softmax(-1)[...,None]
        else:
            weights=(valid/valid.sum(-1,keepdim=True))[:, :,None]
        kpool=(kb*weights).sum(-2)
        vpool=(vb*weights).sum(-2)
        pscore=q@kpool.transpose(-1,-2)/math.sqrt(DIM)
        pscore=pscore+self.slope[None,:,None,None]*(ends[None,:]-qpos[:,None])
        pscore=pscore.masked_fill(~old,-torch.inf)
        if mode=='selected':
            high,chosen=pscore.topk(min(2,pscore.shape[-1]),dim=-1)
            pscore=torch.full_like(pscore,-torch.inf).scatter_(-1,chosen,high)
        rscore=q@k.transpose(-1,-2)/math.sqrt(DIM)
        rscore=(rscore+self.slope[None,:,None,None]*relative).masked_fill(~recent,-torch.inf)
        att=torch.cat((rscore,pscore),dim=-1).softmax(-1)@torch.cat((v,vpool),dim=2)
        return self.out(att.transpose(1,2).reshape(b,q.shape[2],WIDTH))


def new_model(config):
    net=MemoryModel('full')
    # Retain precisely the base model's common initialization for paired seeds.
    weights=net.core.state_dict()
    core=HiddenCore(config)
    missing,unexpected=core.load_state_dict(weights,strict=False)
    assert not unexpected and (not missing or missing==['gate'])
    net.core=core
    return net.cuda()


def main():
    base=Path(__file__).parent
    cfg=json.loads((base/'sealed_manifest.json').read_text())
    for name,expected in cfg['frozen_source_hashes'].items():
        assert hashlib.sha256((base/'reference'/name).read_bytes()).hexdigest()==expected
    records=base/'records'
    ckpts=base/'checkpoints'
    records.mkdir(exist_ok=True)
    ckpts.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('high')
    tests={(split,n,d):tuple(torch.as_tensor(a,device='cuda') for a in fixture(n,d))
           for split,ns,ds in [('fit',TRAIN_N,TRAIN_D),('test',TEST_N,TEST_D)]
           for n in ns for d in ds}
    assert len(tests)==109
    environment=dict(torch=torch.__version__,numpy=np.__version__,gpu=torch.cuda.get_device_name(0),
                     cuda_visible=os.environ.get('CUDA_VISIBLE_DEVICES'),
                     runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (base/'environment.json').write_text(json.dumps(environment,indent=2))
    for seed in sorted({r['seed'] for r in cfg['truth']}):
        rng=np.random.default_rng(seed+11500)
        train=[tuple(torch.as_tensor(a,device='cuda') for a in training(rng,80)) for _ in range(640)]
        for spec in [r for r in cfg['truth'] if r['seed']==seed]:
            start=time.monotonic()
            rid=spec['endpoint']
            torch.manual_seed(seed)
            net=new_model(spec)
            opt=torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.005,fused=True)
            losses=[]; accuracies=[]; history=[]
            for i,(x,y) in enumerate(train):
                lr=.0015*min(1.,(i+1)/20)*(.25+.75*(1+np.cos(np.pi*i/640))*.5)
                opt.param_groups[0]['lr']=lr
                opt.zero_grad(set_to_none=True)
                o=net(x)
                loss=F.cross_entropy(o,y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
                opt.step()
                losses.append(loss.detach())
                accuracies.append((o.detach().argmax(-1)==y).float().mean())
                if (i+1)%80==0:
                    history.append(dict(step=i+1,mean_loss=float(torch.stack(losses).mean()),
                                        mean_acc=float(torch.stack(accuracies).mean())))
                    losses=[];accuracies=[]
            net.eval()
            with (records/f'{rid}.csv').open('w') as f:
                wr=csv.writer(f)
                wr.writerow(['split','n','d','ii','ij','ji','jj','p_correct'])
                for (split,n,d),fixture_data in tests.items():
                    wr.writerow([split,n,d]+eval_cell(net,fixture_data))
            diag={'history':history,'seconds':time.monotonic()-start,
                  'param_count':sum(t.numel() for t in net.parameters()),
                  'gate_norm':float(net.core.gate.detach().norm()) if spec['mode']=='gated' else None}
            torch.save(net.state_dict(),ckpts/f'{rid}.pt')
            (ckpts/f'{rid}.json').write_text(json.dumps(diag,indent=2))
            print(rid,round(diag['seconds'],2),history[-1]['mean_acc'],flush=True)


if __name__=='__main__':
    main()
