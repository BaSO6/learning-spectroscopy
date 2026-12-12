import hashlib
import numpy as np
import torch
import torch.nn.functional as F
from runtime import initialise, hidden, diag, encode
from setup_arms import prep
from protocol import ETA, SUPPORT, UNSEEN, N

class Policy:
    def __init__(self, arm):
        self.model,self.tok,active=initialise()
        prep(self.model,self.tok,active,arm)
        self.params=list(active.values())
        self.names=list(active)
        self.base=self.vector(self.params)
        self.sizes=[p.numel() for p in self.params]
        self.start_hash=hashlib.sha256(self.base.cpu().numpy().tobytes()).hexdigest()
        digits=[self.tok.encode(str(i),add_special_tokens=False) for i in range(10)]
        assert all(len(x)==1 for x in digits) and len(set(x[0] for x in digits))==10
        self.digits=torch.tensor([x[0] for x in digits],device='cuda')
        self.out=self.model.lm_head.weight[self.digits].detach()
        self.yes,self.no=[self.tok.encode(x,add_special_tokens=False)[0] for x in (' Yes',' No')]
        self.probes={s:[encode(self.tok,x) for x in names] for s,names in [('support',SUPPORT),('test',UNSEEN)]}

    @staticmethod
    def vector(tensors):
        return torch.cat([t.detach().reshape(-1) for t in tensors])

    @torch.no_grad()
    def set(self,w):
        for p,v in zip(self.params,w.split(self.sizes)):
            p.copy_(v.view_as(p))

    def read(self,kind):
        return diag(self.model,self.probes[kind],self.yes,self.no,4).flatten()

    def prefix(self,rows):
        return [encode(self.tok,r['prompt']).flatten() for r in rows]

    def sample(self,rows,uniform):
        prefix=self.prefix(rows)
        acts=[]
        selected=[]
        with torch.no_grad():
            for k in range(2):
                h=hidden(self.model,prefix,4)[-1]
                probs=F.softmax(F.linear(h,self.out),dim=1).cpu().double().numpy()
                cdf=np.cumsum(probs,axis=1)
                cdf/=cdf[:,[-1]]
                a=(cdf<uniform[:,k,None]).sum(axis=1)
                acts.append(a)
                selected.append(probs[np.arange(N),a])
                prefix=[torch.cat([p,self.digits[[int(i)]]]) for p,i in zip(prefix,a)]
        return np.stack(acts,axis=1).tolist(), np.stack(selected,axis=1).tolist()

    def scores(self,rows,acts):
        prefix=self.prefix(rows)
        a=torch.as_tensor(acts,device='cuda')
        ids=[torch.cat([p,self.digits[i[:1]]]) for p,i in zip(prefix,a)]
        lens=[len(p) for p in prefix]
        batch=torch.stack([F.pad(p,(0,max(lens)+1-len(p))) for p in ids])
        self.model.model.total_ut_steps=4
        _,hs,_=self.model.model(input_ids=batch,use_cache=False)
        ix=torch.arange(len(rows),device='cuda')
        pos=torch.tensor(lens,device='cuda')
        h=torch.stack([hs[-1][ix,pos-1],hs[-1][ix,pos]],dim=1)
        logp=F.log_softmax(F.linear(h,self.out),dim=-1)
        return logp.gather(2,a[:,:,None]).squeeze(2).sum(1)

    def gradient(self,rows,acts,weights):
        s=self.scores(rows,acts)
        loss=(s*torch.as_tensor(weights,dtype=s.dtype,device=s.device)).mean()
        return self.vector(torch.autograd.grad(loss,self.params))

    def unit_columns(self,rows,acts):
        scores=self.scores(rows,acts)
        eps=0.00012
        columns=[]
        for i in range(N):
            g=self.vector(torch.autograd.grad(scores[i],self.params,retain_graph=i+1<N))
            self.set(self.base+eps*g)
            hi=self.read('support')
            self.set(self.base-eps*g)
            lo=self.read('support')
            self.set(self.base)
            columns.append((hi-lo)*ETA/(2*eps*N))
            # Recompute graph after perturbing the parameter version counters.
            if i+1<N:
                scores=self.scores(rows,acts)
        return np.stack(columns,axis=1)
