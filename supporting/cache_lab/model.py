"""Small causal recurrent event Transformer; all model dimensions are declared here."""
from copy import deepcopy
import math
import torch
from torch import nn

WIDTH, HEADS, DIM, ROUNDS = 64, 4, 16, 3
LATENT, TOPK, WINDOW, BLOCK = 8, 4, 8, 4


class Core(nn.Module):
    def __init__(self, mechanism):
        super().__init__()
        self.mode = mechanism
        self.groups = {'gqa':2, 'mqa':1}.get(mechanism,HEADS)
        self.q = nn.Linear(WIDTH, WIDTH, bias=False)
        latent = mechanism in {'latent','latent_topk'}
        self.down = nn.Linear(WIDTH,LATENT,bias=False) if latent else nn.Identity()
        self.kv = nn.Linear(LATENT if latent else WIDTH,2*self.groups*DIM,bias=False)
        self.out = nn.Linear(WIDTH, WIDTH, bias=False)
        self.norm = nn.LayerNorm(WIDTH)
        self.ff = nn.Sequential(nn.LayerNorm(WIDTH),nn.Linear(WIDTH,128),nn.GELU(),nn.Linear(128,WIDTH))
        self.slope = nn.Parameter(torch.tensor([-.08,-.02,.02,.08]))

    def project(self,x):
        b,l,_=x.shape
        z=self.norm(x)
        q=self.q(z).reshape(b,l,HEADS,DIM).transpose(1,2)
        kv=self.kv(self.down(z)).reshape(b,l,2,self.groups,DIM)
        k,v=(kv[:,:,i].transpose(1,2) for i in range(2))
        return q,k,v

    def read(self,q,k,v,qpos):
        groups=k.shape[1]
        k=k.repeat_interleave(HEADS//groups,dim=1) if groups!=HEADS else k
        v=v.repeat_interleave(HEADS//groups,dim=1) if groups!=HEADS else v
        b,h,l,_=k.shape
        pos=torch.arange(l,device=q.device)
        rel=pos[None,:]-qpos[:,None]
        visible=rel<=0
        if self.mode=='local_block':
            # Materialize one summary for each complete block. Rows retain the
            # incomplete boundary block verbatim until all of it is old enough.
            blocks=l//BLOCK
            ends=pos[BLOCK-1:blocks*BLOCK:BLOCK]
            use=ends[None,:] <= qpos[:,None]-WINDOW
            hidden=((pos[None,:]//BLOCK)*BLOCK+BLOCK-1 <= qpos[:,None]-WINDOW)
            visible=torch.cat((visible & ~hidden,use),dim=-1)
            rel=torch.cat((rel,ends[None,:]-qpos[:,None]),dim=-1)
            def pool(t):
                return t[:,:,:blocks*BLOCK].reshape(b,h,blocks,BLOCK,DIM).mean(3)
            k,v=torch.cat((k,pool(k)),dim=2),torch.cat((v,pool(v)),dim=2)
        scores=q@k.transpose(-1,-2)/math.sqrt(DIM)
        scores=scores+self.slope[None,:,None,None]*rel
        scores=scores.masked_fill(~visible,float('-inf'))
        if self.mode in {'topk','latent_topk'}:
            hi,ix=scores.topk(min(TOPK,scores.shape[-1]),dim=-1)
            scores=torch.full_like(scores,float('-inf')).scatter_(-1,ix,hi)
        att=scores.softmax(dim=-1)@v
        return self.out(att.transpose(1,2).reshape(b,q.shape[2],WIDTH))

    def update(self,x,q,k,v,positions):
        x=x+self.read(q,k,v,positions)
        return x+self.ff(x)

    def forward(self,x):
        q,k,v=self.project(x)
        return self.update(x,q,k,v,torch.arange(x.shape[1],device=x.device))


class MemoryModel(nn.Module):
    def __init__(self,mode):
        super().__init__()
        self.mode=mode
        self.embed=nn.ModuleList(nn.Embedding(n,WIDTH) for n in (5,9,17,4))
        self.core=Core(mode)
        self.readout=nn.Sequential(nn.LayerNorm(WIDTH),nn.Linear(WIDTH,16))
        self.independent=None

    def frozen_copy(self):
        cloned=deepcopy(self)
        cloned.independent=nn.ModuleList(deepcopy(self.core) for _ in range(ROUNDS))
        cloned.requires_grad_(False)
        return cloned

    def forward(self,tokens):
        x=sum(layer(tokens[:,:,i]) for i,layer in enumerate(self.embed))
        if self.mode=='mean_round':
            # The query sees the mean of the *complete* three per-round prefix
            # caches even in query round zero. Prefix computation is causal.
            prefix=x[:,:-1]; state=x[:,-1:]; n=prefix.shape[1]
            kp=[]; vp=[]
            for _ in range(ROUNDS):
                q,k,v=self.core.project(prefix)
                kp.append(k); vp.append(v)
                prefix=self.core.update(prefix,q,k,v,torch.arange(n,device=x.device))
            km=torch.stack(kp).mean(0); vm=torch.stack(vp).mean(0)
            for _ in range(ROUNDS):
                q,k,v=self.core.project(state)
                state=self.core.update(state,q,torch.cat((km,k),2),torch.cat((vm,v),2),torch.arange(n,n+1,device=x.device))
            x=state
        else:
            for r in range(ROUNDS):
                x=(self.core if self.independent is None else self.independent[r])(x)
        return self.readout(x[:,-1])
