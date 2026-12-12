"""Train the matched last-query readers and measure paired output-only edits."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

FAMILIES = ('mha','gqa','mqa','mla','dsa','csa','window')
SEEDS = (1171,2393,3529,4787)
L,H,D,W,R = 24,4,16,64,4
WIN, STRIDE, OLD, N_TEST = 4,4,20,512
STEPS, BATCH = 600,96


def tape(seed,n, crowded=None, comp=None, recent=None):
    rng=np.random.default_rng(seed)
    idx=np.arange(n)
    g=rng.integers(8,size=n)
    s=rng.integers(4,size=n)
    y=rng.integers(8,size=n)
    alt=(y+rng.integers(1,8,size=n))%8
    crowded=np.broadcast_to(rng.integers(2,size=n) if crowded is None else crowded,(n,))
    comp=np.broadcast_to(2*rng.integers(2,size=n) if comp is None else comp,(n,))
    recent=np.broadcast_to(rng.integers(2,size=n) if recent is None else recent,(n,))
    # Use the same random tape, values and permutations for every test cell.
    # Training random draws above depend only on whether the arguments are supplied.
    mem=np.zeros((n,L,3),dtype=np.int64)
    mem[:,:,0]=8
    mem[:,:,2]=8
    active=[9,10,11,12,13,16,17,1,4,7,20,21,22,23]
    for j,pos in enumerate(active):
        group=(g+rng.integers(1,8,size=n))%8
        mem[:,pos,0]=np.where(comp>j,g,group)
        # Competitor subkeys are unequal, other groups may share the target subkey.
        any_sub=rng.integers(4,size=n)
        wrong_sub=(s+rng.integers(1,4,size=n))%4
        mem[:,pos,1]=np.where(comp>j,wrong_sub,any_sub)
        mem[:,pos,2]=rng.integers(8,size=n)
    mem[:,8,:]=np.stack((g,s,y),axis=-1)
    sparse=~crowded.astype(bool)
    for a,b in [(9,2),(10,3),(11,6)]:
        mem[sparse,a,:],mem[sparse,b,:]=mem[sparse,b,:].copy(),mem[sparse,a,:].copy()
    move=recent.astype(bool)
    mem[move,8],mem[move,22]=mem[move,22].copy(),mem[move,8].copy()
    # Preserve block membership while randomizing absolute position and block offset.
    block_perm=np.argsort(rng.random((n,5)),axis=1)
    order=np.concatenate((block_perm,np.full((n,1),5)),axis=1)
    offsets=np.argsort(rng.random((n,6,4)),axis=2)
    order=(order[:,:,None]*4+offsets).reshape(n,L)
    mem=mem[idx[:,None],order]
    pos=np.argmax(order==np.where(move,22,8)[:,None],axis=1)
    assert (mem[idx,pos,2]==y).all()
    return tuple(torch.as_tensor(a,device='cuda') for a in
                 (mem,np.stack((g,s),axis=1),y,alt,pos))


def rms(x):
    return F.normalize(x,dim=-1)*math.sqrt(x.shape[-1])


def rope(x, pos):
    """x=(batch,sequence,heads,channels), real rotations on its last four dimensions."""
    dev=x.device
    pp=torch.as_tensor(pos,dtype=x.dtype,device=dev).reshape(1,-1,1,1)
    angles=pp*torch.tensor([1.,.01],dtype=x.dtype,device=dev)
    u,v=x[...,-4::2],x[...,-3::2]
    rot=torch.stack((u*angles.cos()-v*angles.sin(),u*angles.sin()+v*angles.cos()),dim=-1)
    return torch.cat((x[...,:-4],rot.flatten(-2)),dim=-1)


class Compressor(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.vec=nn.Linear(W,2*dim,bias=False)
        self.gate=nn.Linear(W,2*dim,bias=False)
        self.bias=nn.Parameter(torch.zeros(STRIDE,2*dim))
        self.dim=dim

    def forward(self,x, uniform=False):
        b=x.shape[0]
        vals=self.vec(x).view(b,OLD//4,4,2*self.dim)
        scores=self.gate(x).view_as(vals)+self.bias
        if uniform:
            scores=torch.zeros_like(scores)
        def overlap(t, blank):
            earlier=t[:,:,:,:self.dim]
            pad=torch.full_like(earlier[:,:1],blank)
            prev=torch.cat((pad,earlier[:,:-1]),dim=1)
            return torch.cat((prev,t[:,:,:,self.dim:]),dim=2)
        vec=overlap(vals,0.)
        weights=overlap(scores,-torch.inf).softmax(2)
        return rms((weights*vec).sum(dim=2))


class Indexer(nn.Module):
    def __init__(self, compress):
        super().__init__()
        self.compress=compress
        self.q=nn.Linear(W,2*8,bias=False)
        self.k=Compressor(8) if compress else nn.Linear(W,8,bias=False)
        self.w=nn.Linear(W,2,bias=False)
    def forward(self,query,items,pos):
        key=rope(self.k(items).unsqueeze(2),pos).squeeze(2)
        qq=rope(self.q(query).reshape(-1,1,2,8),[L]).squeeze(1)
        logits=torch.einsum('bhd,bld->bhl',qq,key).relu()/math.sqrt(8)
        return (self.w(query)[:,:,None]*logits).sum(1)/math.sqrt(2)


class Reader(nn.Module):
    def __init__(self, family):
        super().__init__()
        self.family=family
        self.g=nn.Embedding(9,W)
        self.s=nn.Embedding(4,W)
        self.v=nn.Embedding(9,W)
        self.i_norm=nn.LayerNorm(W)
        self.q_norm=nn.LayerNorm(W)
        self.q=nn.Linear(W,H*D,bias=False)
        self.out=nn.Linear(H*D,W)
        self.head=nn.Sequential(nn.LayerNorm(W),nn.Linear(W,W),nn.GELU(),nn.Linear(W,8))
        if family in ('mla','dsa'):
            self.down=nn.Linear(W,12,bias=False)
            self.up_k=nn.Linear(12,H*(D-R),bias=False)
            self.up_v=nn.Linear(12,H*D,bias=False)
            self.poskey=nn.Linear(W,R,bias=False)
        elif family=='csa':
            self.raw=nn.Linear(W,D,bias=False)
            self.pool=Compressor(D)
        else:
            self.kv_heads={'mha':4,'gqa':2,'mqa':1,'window':4}[family]
            self.keys=nn.Linear(W,self.kv_heads*D,bias=False)
            self.vals=nn.Linear(W,self.kv_heads*D,bias=False)
        if family in ('dsa','csa'):
            self.indexer=Indexer(family=='csa')

    def forward(self,mem,qq,mode='native',forced=None):
        x=self.i_norm(self.g(mem[:,:,0])+self.s(mem[:,:,1])+self.v(mem[:,:,2]))
        query=self.q_norm(self.g(qq[:,0])+self.s(qq[:,1]))
        q=rope(self.q(query).reshape(-1,1,H,D),[L]).squeeze(1)
        b=len(mem)
        positions=list(range(L))
        subset=None
        index_logits=None
        if self.family in ('mla','dsa'):
            latent=self.down(x)
            kc=self.up_k(latent).reshape(b,L,H,D-R)
            kp=rope(self.poskey(x).unsqueeze(2),positions).expand(-1,-1,H,-1)
            keys=torch.cat((kc,kp),dim=-1)
            vals=self.up_v(latent).reshape(b,L,H,D)
            if self.family=='dsa':
                index_logits=self.indexer(query,x,positions)
                subset=index_logits.topk(4,dim=-1).indices
        elif self.family=='csa':
            pos_old=list(range(0,OLD,STRIDE))
            p=self.pool(x[:,:OLD],uniform=mode=='uniform')
            kp=rope(p.unsqueeze(2),pos_old)
            kr=rope(rms(self.raw(x[:,OLD:])).unsqueeze(2),positions[OLD:])
            keys=torch.cat((kp,kr),dim=1).expand(-1,-1,H,-1)
            vals=keys
            index_logits=self.indexer(query,x[:,:OLD],pos_old)
            subset=index_logits.topk(2,dim=-1).indices
        else:
            expand=lambda z:z.view(b,L,self.kv_heads,D).repeat_interleave(H//self.kv_heads,dim=2)
            keys=rope(expand(self.keys(x)),positions)
            vals=expand(self.vals(x))
        energy=torch.einsum('bhd,blhd->bhl',q,keys)/math.sqrt(D)
        aux=energy.new_zeros(())
        if index_logits is not None:
            if forced is not None:
                subset=forced
            n=index_logits.shape[1]
            # Teacher uses all candidates in the compressed (CSA) or raw (DSA)
            # pool before selection. Gradients here update only the indexer path
            # plus its shared lexical front end.
            target=energy[:,:,:n].detach().softmax(-1).mean(1)
            aux=F.kl_div(index_logits.log_softmax(-1),target,reduction='batchmean')
            mask=torch.ones_like(energy[:,0,:],dtype=torch.bool)
            if mode!='dense':
                mask[:,:n]=False
                if mode!='no_old':
                    mask.scatter_(1,subset,True)
                energy=energy.masked_fill(~mask[:,None,:],-torch.inf)
        if self.family=='window':
            energy=energy.clone()
            energy[:,:,:OLD]=-torch.inf
        result=torch.einsum('bhl,blhd->bhd',energy.softmax(-1),vals).reshape(b,H*D)
        return self.head(query+self.out(result)),aux,subset


@torch.inference_mode()
def metrics(net, tape_data, mode='native'):
    x,q,y,alt,pos=tape_data
    batch=torch.arange(len(y),device=y.device)
    x_alt=x.clone()
    x_alt[batch,pos,2]=alt
    logits,_,sel=net(x,q,mode)
    p=logits.softmax(-1)
    logits2,_,_=net(x_alt,q,mode)
    p2=logits2.softmax(-1)
    effect=lambda other:.5*(p[batch,y]-other[batch,y]+other[batch,alt]-p[batch,alt])
    delta=effect(p2)
    result=dict(acc=float((p.argmax(-1)==y).float().mean()),p=float(p[batch,y].mean()),
                switch_V=float(delta.mean()),mean_TV=float((p-p2).abs().sum(-1).mean()*.5))
    if net.family in ('dsa','csa') and mode=='native':
        if net.family=='dsa':
            cover=(sel==pos[:,None]).any(-1)
        else:
            block=(pos//4)[:,None]
            cover=(pos>=OLD)|(sel==block).any(-1)|(sel==block+1).any(-1)
        fixed=net(x_alt,q,mode,forced=sel)[0].softmax(-1)
        fe=effect(fixed)
        for label,mask in [('covered',cover),('excluded',~cover)]:
            result[label+'_count']=int(mask.sum())
            if mask.any():
                result[label+'_fixed_V']=float(fe[mask].mean())
                result[label+'_max_prob_change']=float((p[mask]-fixed[mask]).abs().max())
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    out=args.out
    out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    meta=dict(torch=torch.__version__,numpy=np.__version__,gpu=torch.cuda.get_device_name(0),
              cuda_visible=os.environ.get('CUDA_VISIBLE_DEVICES'),
              sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (out/'environment.json').write_text(json.dumps(meta,indent=2))
    tests={(dense,c,recent):tape(7834991,N_TEST,dense,c,recent) for dense in (0,1)
           for c in (0,4) for recent in (0,1)}
    for seed in SEEDS:
        # Pre-generate identical minibatches across families.
        examples=[tape([seed,step,317],BATCH)[:3] for step in range(STEPS)]
        for family in FAMILIES:
            start=time.monotonic()
            torch.manual_seed(seed)
            net=Reader(family).cuda()
            opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.01,fused=True)
            log=[]
            for step,(x,q,y) in enumerate(examples,1):
                opt.zero_grad(set_to_none=True)
                logits,aux,_=net(x,q,mode='dense' if step<=50 else 'native')
                lm=F.cross_entropy(logits,y)
                loss=lm+.75*aux
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
                opt.step()
                if step%100==0:
                    log.append([step,float(lm.detach()),float(aux.detach())])
            net.eval()
            table={f'crowd{d}_comp{c}_recent{r}':metrics(net,v) for (d,c,r),v in tests.items()}
            unseen=tests[1,4,0]
            modes={'dsa':['dense'],'csa':['dense','uniform','no_old']}.get(family,[])
            ablate={m:metrics(net,unseen,m) for m in modes}
            name=f'{family}_{seed}'
            torch.save(net.state_dict(),out/(name+'.pt'))
            row=dict(name=name,family=family,seed=seed,parameters=sum(p.numel() for p in net.parameters()),
                     training=log,cells=table,ablations=ablate,wall_s=round(time.monotonic()-start,2))
            (out/(name+'.json')).write_text(json.dumps(row))
            print(name, row['wall_s'], log[-1][1],flush=True)


if __name__=='__main__':
    main()
