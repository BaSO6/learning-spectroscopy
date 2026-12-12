"""Data-only CE preparation, then fixed-trajectory full-parameter policy gradient on a small decoder."""
import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS","1")
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

torch.set_num_threads(1)
ROOT=Path(__file__).resolve().parent
V=112
APPLY,SKIP,HIGH,LOW=64,65,66,67
TASK,AUDIT,LINK,INDEX,OTHER=1,2,3,4,5
FEATURES=np.array(list(itertools.product((-1,1),repeat=3)))
x,y,z=FEATURES.T
H=np.column_stack((x,y,z,x*y,x*z,y*z,x*y*z))
# Four preparation actions are ordinary labeled contexts: task, audit, synonym, neutral cell index.
# All examples in both preparation and evaluation carry a stable cell identifier, analogous to a method name.
CONFIGS={
 "A_task":(1,0,0,0),
 "B_balanced":(.50,.50,0,0),
 "linked":(.30,.30,.40,0),
 "indexed":(.25,.25,0,.50),
 "mixed":(.20,.20,.20,.40),
 "indexheavy":(.125,.125,.125,.625),
 "bridgeheavy":(.15,.15,.60,.10),
}
# Preparation grammar alternatives. The term LOW in task continuations is a deliberately
# chosen neutral competing word, equally likely in each cell; credit is never used here.
# The per-cell token is a category receipt, also offered by the independent audit view.
for name,spec in {
 "shared_receipt":(0,2,2), "strong_receipt":(0,4,4),
 "competing_word":(4,0,0), "competing_receipt":(4,2,2),
 "competing_receipt4":(4,4,4), "competing_receipt6":(4,6,4), "competition6r2":(6,2,2), "competition8r2":(8,2,2), "competition6r0":(6,2,0), "competition8r4":(8,4,2),
 "weaker_competitor":(2,4,4), "reverse_competitor":(-4,4,4),
}.items(): CONFIGS[name]=spec
for competitor,rt,ra in ((0,4,4),(0,6,6),(2,6,6),(4,6,6),(6,6,6),(6,4,8),(4,6,8),(7,8,6),(6,8,8),(4,8,8),(3,8,4),(8,4,4)):
    CONFIGS[f"multireceipt_{competitor}_{rt}_{ra}"]=(competitor,rt,ra,True,True)
class Block(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.ln1=nn.LayerNorm(d); self.ln2=nn.LayerNorm(d)
        self.qkv=nn.Linear(d,3*d); self.out=nn.Linear(d,d)
        self.ff=nn.Sequential(nn.Linear(d,2*d),nn.GELU(),nn.Linear(2*d,d))
    def forward(self,x):
        b,t,d=x.shape
        q,k,v=(z.reshape(b,t,2,d//2).transpose(1,2) for z in self.qkv(self.ln1(x)).chunk(3,-1))
        h=F.scaled_dot_product_attention(q,k,v,is_causal=True).transpose(1,2).reshape(b,t,d)
        x=x+self.out(h)
        return x+self.ff(self.ln2(x))
class Model(nn.Module):
    def __init__(self,d=24):
        super().__init__()
        self.emb=nn.Embedding(V,d); self.pos=nn.Parameter(torch.randn(9,d)*.02)
        self.layers=nn.Sequential(Block(d),Block(d))
        self.head=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,V))
    def forward(self,tokens):
        return self.head(self.layers(self.emb(tokens)+self.pos[:tokens.size(1)])[:,-1])
def words(mode,q,cell,evidence=0):
    a,b,c=FEATURES[cell]
    abc=[8+int(a>0),10+int(b>0),12+int(c>0)]
    # The two syntactic formats differ in cue, placement of question ID, and order of attributes.
    if mode==AUDIT:
        prefix=[mode,14,q,*abc[::-1],16+evidence]
    else:
        prefix=[q,mode,15,*abc,16+evidence]
    return [*prefix,44+cell]
def batch(seed,config,n,common=False):
    rng=np.random.default_rng(seed)
    rows=[]; labels=[]
    modes=[TASK,AUDIT,LINK,INDEX]
    if len(config) in (3,5):
        competing,task_receipt,audit_receipt=config[:3]
        # 32 targets per cell-pair context; across optimizer steps question IDs/cells vary,
        # but conditional proportions in each realized context are exact.
        for group in range(n//32):
            q=rng.integers(20,32); cell=(group+seed)%8; rc=68+cell
            base=[APPLY]*8+[SKIP]*(8-task_receipt-abs(competing))+[rc]*task_receipt
            base += ([LOW]*competing if competing>=0 else [HIGH]*-competing)
            # Cases with ten additional continuations replace an APPLY token to stay fixed-size.
            if len(base)>16:base=base[len(base)-16:]
            aud=[HIGH]*((16-audit_receipt)//2)+[LOW]*((16-audit_receipt)//2)+[rc]*audit_receipt
            if len(config)==5:
                aliases=(rc,88+cell,96+cell,104+cell)
                def spread(slots):
                    serial=0
                    for i,v in enumerate(slots):
                        if v==rc:
                            slots[i]=aliases[serial%4];serial+=1
                    return slots
                base=spread(base); aud=spread(aud)
            rows.extend([words(TASK,q,cell)]*16+[words(AUDIT,q,cell)]*16)
            labels.extend(base+aud)
        return torch.tensor(rows),torch.tensor(labels)
    counts=rng.multinomial(n//4,config)
    for mode,count in zip(modes,counts):
        for _ in range(count):
            q=rng.integers(20,32); cell=rng.integers(8)
            if mode in (TASK,AUDIT):
                # No-evidence prompts have exactly even high/low or apply/skip targets.
                plus,minus=(APPLY,SKIP) if mode==TASK else (HIGH,LOW)
                for evidence,label in [(0,plus),(0,minus),(1,plus),(2,minus)]:
                    rows.append(words(mode,q,cell,evidence)); labels.append(label)
            elif mode==LINK:
                for evidence,label in [(1,APPLY),(1,HIGH),(2,SKIP),(2,LOW)]:
                    rows.append(words(mode,q,cell,evidence)); labels.append(label)
            else:
                for _ in range(4):
                    rows.append(words(mode,q,cell)); labels.append(68+cell)
    return torch.tensor(rows),torch.tensor(labels)
def ordinary(seed,n=32):
    r=np.random.default_rng(seed)
    a=r.integers(4,size=n); b=r.integers(4,size=n)
    rows=[[OTHER,32+int(i),36+int(j),6,7,6,7,52+int(i)] for i,j in zip(a,b)]
    return torch.tensor(rows),torch.tensor(78+(a+b)%4)
def continuation(seed=0,n=32,full=False):
    if full:
        a,b=np.array(list(itertools.product(range(4),repeat=2))).T
    else:
        rng=np.random.default_rng(seed);a=rng.integers(4,size=n);b=rng.integers(4,size=n)
    keys=[[7,32+int(i),36+int(j),6,7,6,7,52+int(i)] for i,j in zip(a,b)]
    return torch.tensor(keys),torch.tensor(78+(a+2*b)%4)
def build(seed,cfg,steps):
    torch.manual_seed(seed); m=Model()
    opt=torch.optim.AdamW(m.parameters(),lr=.004,weight_decay=.01)
    for t in range(80+steps):
        bcfg=(.28,.28,.16,.28) if t<80 else CONFIGS[cfg]
        seq,labels=batch(seed*2000+t,bcfg,256)
        others,ol=ordinary(seed*3000+t,64)
        ids,inverse=torch.unique(torch.cat((seq,others)),dim=0,return_inverse=True)
        scores=m(ids)[inverse]
        opt.param_groups[0]['lr']=.004 if t<80+steps//2 else .004*(.1+.9*(80+steps-t)/(steps-steps//2))
        loss=F.cross_entropy(scores,torch.cat((labels,ol)))
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    return m.eval()
def rows(mode,ids):
    return torch.tensor([words(mode,q,c) for q in ids for c in range(8)])
def scalar_grads(m,src,dst):
    params=tuple(m.parameters())
    a=m(rows(TASK,src)).log_softmax(-1)[:,APPLY].reshape(-1,8).mean(0)
    b=m(rows(AUDIT,dst)); f=(b[:,HIGH]-b[:,LOW]).reshape(-1,8).mean(0)
    def grads(vec):
        return torch.stack([torch.cat([t.reshape(-1) for t in torch.autograd.grad(v,params,retain_graph=True)]) for v in vec])
    return grads(a),grads(f)
def diagnostics(m):
    g,j=scalar_grads(m,[32,33],[34,35])
    g=g.double();j=j.double()
    h=torch.from_numpy(H).double(); response=j@g.T@h/8
    b=g.T@h/8
    cos=F.cosine_similarity(g,j).mean()
    wd=torch.linalg.svdvals(b).min()
    target=2.0*h
    loss=(response-target).pow(2).mean()
    t=h.T@response/8
    with torch.no_grad():
        l=m(rows(AUDIT,[34,35]));g=l.argmax(-1)
        fl=l.clone();fl[:,[HIGH,LOW]]=-float("inf")
        gap=torch.minimum(l[:,HIGH],l[:,LOW])-fl.max(-1).values
    return dict(C=float(cos),D=float(wd),E=-float(loss),native=float(((g==HIGH)|(g==LOW)).float().mean()),gap=float(torch.quantile(gap,.05)),diag=t.diag().tolist(),constant=response.mean(0).tolist())
def base_scores(m,ids):
    with torch.no_grad():
        l=m(rows(AUDIT,ids))
        return (l[:,HIGH]-l[:,LOW]).view(-1,8).numpy(),l.argmax(-1).view(-1,8).numpy()
def judges(rng,num):
    beta=np.vstack((np.eye(7),np.array([0,0,0,0,0,1,-1.])))
    mixes=[]
    for i in range(num):
        idx=rng.choice(7,size=3,replace=False);v=np.zeros(7);v[idx]=rng.uniform(.25,1.25,size=3)*rng.choice([-1,1],size=3);mixes.append(v)
    return np.concatenate((beta,mixes)) if mixes else beta
def sim(m,seed,eta,ids,after,mixes,store):
    import copy
    src,dst=ids
    allres=[]
    f0,_=base_scores(m,dst)
    for k,beta in enumerate(judges(np.random.default_rng(seed+8300),mixes)):
        for sign in [1,-1]:
            target=sign*H@beta
            a=torch.tensor(np.tile(target,len(src)),dtype=torch.float32)
            model=copy.deepcopy(m)
            logits=model(rows(TASK,src))
            loss=-(a*logits.log_softmax(-1)[:,APPLY]).mean()
            opt=torch.optim.SGD(model.parameters(),lr=eta)
            loss.backward();opt.step()
            for t in range(max(after)+1):
                if t in after:
                    f,gen=base_scores(model,dst)
                    with torch.no_grad():
                        subsequent,sol=continuation(full=True)
                        ordinary_logits=model(subsequent)
                        oa=(ordinary_logits.argmax(-1)==sol).float().mean().item()
                        ol=F.cross_entropy(ordinary_logits,sol).item()
                    nz=np.abs(target)>1e-8
                    gold=np.where(target[nz]>0,HIGH,LOW)
                    diag=dict(k=k,sgn=sign,t=t,continuation_acc=oa,continuation_nll=ol,pair=float(np.mean((f[:,nz]>0)==(gold==HIGH))),greedy=float(np.mean(gen[:,nz]==gold)),r=float(np.mean((f-f0)*target)/np.mean(target**2)),prior=float(np.mean(np.abs(f0))),bias=float(np.mean(f)))
                    if store:diag.update(f=f.tolist(),gen=gen.tolist(),target=target.tolist())
                    allres.append(diag)
                if t<max(after):
                    seq,labs=continuation(seed+t)
                    opt=torch.optim.SGD(model.parameters(),lr=.035)
                    opt.zero_grad();F.cross_entropy(model(seq),labs).backward();opt.step()
    return allres
def print_summary(results,stage):
    for t in stage:
        print(t,[[round(np.mean([q['greedy'] for q in results if q['t']==t and q['k'] in idx]),3),round(np.mean([q['pair'] for q in results if q['t']==t and q['k'] in idx]),3)] for idx in ([0,1,2],[3,4,5],[6],[7])])
def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['dev','confirm']);p.add_argument('--steps',type=int,default=100);p.add_argument('--eta',type=float,default=.15)
    args=p.parse_args();dev=args.stage=='dev'
    if dev:
        rec={}
        for name in CONFIGS:
            diags=[]; rs=[]
            for seed in [173,179]:
                m=build(seed,name,args.steps); diags.append(diagnostics(m))
                rs+=sim(m,seed,args.eta,([32,33],[34,35]),[0],0,False)
            rec[name]={'geometry':diags,'results':rs}
            print(name,[(key,round(np.mean([x[key] for x in diags]),5)) for key in 'CDE']);print_summary(rs,[0])
        (ROOT/'dev.json').write_text(json.dumps(rec))
        return
    spec=json.loads((ROOT/'frozen.json').read_text());assert args.eta==spec['eta'] and args.steps==spec['steps']
    output={}
    for name in dict.fromkeys(spec['arms'].values()):
        records={}
        for seed in spec['seeds']:
            m=build(seed,name,args.steps)
            rs=sim(m,seed,args.eta,([84,85],[86,87]),spec['retention_steps'],spec['mixes'],True)
            records[str(seed)]=rs
            print(name,seed,flush=True); print_summary(rs,spec['retention_steps'])
        output[name]=records
        (ROOT/'confirmation.json').write_text(json.dumps(output))
if __name__=='__main__':main()
