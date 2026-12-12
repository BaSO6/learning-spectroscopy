"""Data selection for native credit readout, with an explicit public cell token.
The ordinary and audit completions use disjoint tokens. No optimizer reads a
credit label until after SFT. Each endpoint is evaluated with vocabulary argmax.
"""
import argparse
import copy
import json
import itertools
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parent
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
ATTR=torch.tensor(list(itertools.product([-1,1],repeat=3)),dtype=torch.float32)
x,y,z=ATTR.T
H=torch.stack((x,y,z,x*y,x*z,y*z,x*y*z),dim=1)
V=75
SUBMIT,HOLD,HIGH,LOW=1,2,3,4
ORD,AUD=5,6
NEUTRAL,BRIGHT,DIM=7,8,9
# Each named semantic cell is a public encoding of the three attributes, common
# to both input formats. The ordinary and audit text have separate mode tokens.
def inputs(question,mode,cue,cells=None,address=True):
    cell=torch.arange(8) if cells is None else torch.as_tensor(cells)
    cue=torch.full_like(cell,cue) if isinstance(cue,int) else cue
    bits=(ATTR[cell]>0).long()
    if mode==ORD:
        props=torch.stack([10+bits[:,0],12+bits[:,1],14+bits[:,2]],1)
    else:
        props=torch.stack([14+bits[:,2],10+bits[:,0],12+bits[:,1]],1)
    return torch.column_stack((torch.full_like(cell,40+question),torch.full_like(cell,mode),
                               props,cue,20+cell if address else torch.full_like(cell,28)))
class LM(nn.Module):
    """One causal self-attention block. Only the final-position prediction is needed."""
    def __init__(self):
        super().__init__()
        d=32
        self.emb=nn.Embedding(V,d)
        self.pos=nn.Parameter(torch.zeros(7,d))
        self.ln=nn.LayerNorm(d)
        self.qkv=nn.Linear(d,3*d)
        self.o=nn.Linear(d,d)
        self.mlp=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,2*d),nn.GELU(),nn.Linear(2*d,d))
        self.out=nn.Linear(d,V)
    def forward(self,ids):
        h=self.emb(ids)+self.pos
        q,k,v=self.qkv(self.ln(h)).chunk(3,-1)
        scores=(q[:,-1:]@k.transpose(1,2))/(h.shape[-1]**.5)
        last=h[:,-1]+self.o((scores.softmax(-1)@v)[:,0])
        return self.out(last+self.mlp(last))
def cases(kind,direction):
    # Direction instructs two neutral indicators: both codings are valid conventions
    # for these preparation-only markers. They are absent whenever a judge is applied.
    batches=[]
    for mode in [ORD,AUD]:
        if kind=='plain' and mode==AUD: continue
        pos,neg=(SUBMIT,HOLD) if mode==ORD else (HIGH,LOW)
        for cue in [NEUTRAL,BRIGHT,DIM]:
            if kind=='flat' and cue!=NEUTRAL and mode==AUD: continue
            if cue==NEUTRAL or kind=='flat' and mode==AUD:
                ys=(pos,neg)
            else:
                polarity=(cue==BRIGHT)
                if mode==AUD and direction=='inverse':polarity=not polarity
                ys=(pos if polarity else neg,)
            for ans in ys:
                batches.append((mode,cue,ans))
    return batches
def prep(seed,spec,cfg):
    torch.manual_seed(seed); m=LM()
    kind,direction,pair_weight=spec
    data=cases(kind,direction); rng=np.random.default_rng(119)
    opt=torch.optim.AdamW(m.parameters(),lr=.003,weight_decay=.001)
    for step in range(cfg['steps']):
        parts=[];labs=[];weights=[]
        for mode,cue,ans in data:
            q=int(rng.integers(0,4))
            parts.append(inputs(q,mode,cue))
            labs.extend([ans]*8)
            weights.extend([pair_weight if cue==NEUTRAL else 1.]*8)
        # Identical token budget: draw exactly 128 completions, structured balanced
        # sampling over cells, and pair neutral labels at exactly the same input.
        ids=torch.cat(parts)
        lab=torch.tensor(labs); ws=torch.tensor(weights)
        # Enumerated deterministic empirical corpus, normalized weights per stratum.
        # Fixed batch token budget via 16 eight-cell groups with integer allocation.
        stage=(step%4)
        masked=np.asarray([n if cue!=NEUTRAL else 0 for n,(_,cue,_) in enumerate(data)])
        # Sampling rows in groups preserves sign pairings for the neutral examples.
        neutral=[i for i,(_,cue,_) in enumerate(data) if cue==NEUTRAL]
        cue_rows=[i for i,(_,cue,_) in enumerate(data) if cue!=NEUTRAL]
        unit=len(neutral); nn_groups=min(16,(round(16*pair_weight/(pair_weight+1)/unit)*unit))
        rg=neutral*(nn_groups//unit)
        if cue_rows: rg+=[cue_rows[(i+stage)%len(cue_rows)] for i in range(16-len(rg))]
        else: rg+=[neutral[i%unit] for i in range(16-len(rg))]
        idx=torch.tensor(rg)[:,None]*8+torch.arange(8)
        # No distinction among arms in token counts, optimizer, or number of updates.
        opt.zero_grad()
        F.cross_entropy(m(ids[idx.flatten()]),lab[idx.flatten()]).backward();opt.step()
    return m.eval()
def observables(m,qwrite,qread,address=True):
    task=m(inputs(qwrite,ORD,NEUTRAL,address=address)).log_softmax(-1)[:,SUBMIT]
    a=m(inputs(qread,AUD,NEUTRAL,address=address));f=a[:,HIGH]-a[:,LOW]
    def jac(rows):
        return torch.stack([torch.cat([g.flatten() for g in torch.autograd.grad(s,tuple(m.parameters()),retain_graph=True)]) for s in rows])
    G=jac(task);J=jac(f)
    Fmat=J@(G.T@H)/8
    W=G.T@H/8
    norm=lambda v: v.norm(dim=-1).clamp_min(1e-12)
    return dict(transfer=Fmat.detach().numpy(),cos=float(((J*G).sum(-1)/(norm(J)*norm(G))).mean()),write=float(torch.linalg.svdvals(W)[-1]),bias=float(f.abs().mean().detach()))
def no_grad_copy(dst,src):
    with torch.no_grad():
        for a,b in zip(dst.parameters(),src.parameters()):a.copy_(b)
def hidden_rules(seed,nmix):
    rng=np.random.default_rng(seed)
    b=list(np.eye(7)); names=['x','y','z','xy','xz','yz','xyz']
    b.append(np.array([0,0,0,0,0,1.,-1.]));names.append('yz-xyz')
    for i in range(nmix):
        # All orders present, no coefficient used in SFT or corpus selection.
        v=np.zeros(7)
        for block in ([0,1,2],[3,4,5],[6]):
            v[rng.choice(block)]=rng.choice([-1,1])*rng.uniform(.25,1.)
        b.append(v/np.linalg.norm(v));names.append('mix'+str(i))
    return [(n,sign,H@torch.tensor(beta,dtype=torch.float32)*sign) for n,beta in zip(names,b) for sign in [1,-1]]
def native(m,qs,credit,address=True):
    with torch.no_grad():
        logits=m(torch.cat([inputs(q,AUD,NEUTRAL,address=address) for q in qs]))
        f=(logits[:,HIGH]-logits[:,LOW]).view(-1,8)
        pred=logits.argmax(-1).view(-1,8)
    keep=credit.abs()>1e-5; label=(credit[keep]>0).long()
    gold=torch.where(label.bool(),HIGH,LOW)
    return dict(greedy=float((pred[:,keep]==gold).float().mean()),binary=float(((f[:,keep]>0)==label.bool()).float().mean()),slope=float((f*credit).mean()/credit.square().mean()),scores=f.tolist(),pred=pred.tolist())
def evaluate(base,seed,cfg,dev=False):
    rows=[]
    qtrain=4 if dev else 9
    qs=[5,6] if dev else [10,11,12]
    rules=hidden_rules(51007 if dev else seed+900001,0 if dev else 5)
    for name,sign,credit in rules:
        m=copy.deepcopy(base)
        opt=torch.optim.SGD(m.parameters(),lr=cfg['eta'])
        task=m(inputs(qtrain,ORD,NEUTRAL)).log_softmax(-1)[:,SUBMIT]
        loss=-(credit*task).mean();opt.zero_grad();loss.backward();opt.step()
        endpoints={'0':native(m,qs,credit)}
        if not dev:
            # Ordinary supervised examples at eight distinct cells. Audit tags, labels
            # and hidden rules are absent. Includes both possible ordinary actions.
            opt=torch.optim.SGD(m.parameters(),lr=cfg['ret_lr'])
            for st in range(64):
                ins=torch.cat([inputs(13+(st%4),ORD,br) for br in (BRIGHT,DIM)])
                gold=torch.tensor([SUBMIT]*8+[HOLD]*8)
                opt.zero_grad();F.cross_entropy(m(ins),gold).backward();opt.step()
            endpoints['64']=native(m,qs,credit)
        rows.append(dict(judge=name,orientation=sign,eval=endpoints))
    return rows
SPECS={'A':['plain','same',1.],'B':['flat','same',1.]}
for code in ('same','inverse'):
    for mass in (.33,1.,3.,7.):
        SPECS[code+str(mass)]=['semantic',code,mass]
CONFIG={'steps':180,'eta':.20,'ret_lr':.001,'c':1.0}
def dev_main():
    keys=list(SPECS); scores={k:[] for k in keys}
    for seed in (3801,3809):
        for key,spec in SPECS.items():
            m=prep(seed,spec,CONFIG)
            v=observables(m,4,5)
            Fm=v.pop('transfer')
            v['joint']=float(((Fm-CONFIG['c']*H.numpy())**2).mean())
            v['diag']=(H.numpy().T@Fm/8).diagonal().tolist()
            scores[key].append(v)
    winner=lambda col,fn:fn(keys,key=lambda key:np.mean([z[col] for z in scores[key]]))
    arms={'A':'A','B':'B','C':winner('cos',max),'D':winner('write',max),'E':winner('joint',min)}
    o=dict(config=CONFIG,pool=SPECS,dev=scores,arms=arms,seeds=[7901,7907,7919,7927,7933,7937])
    (ROOT/'freeze.json').write_text(json.dumps(o,indent=2))
    print('arms',arms,flush=True)
    for key,v in scores.items(): print(key,{k:round(np.mean([i[k] for i in v]),3) for k in ['joint','cos','write','bias']})
def test_main():
    o=json.loads((ROOT/'freeze.json').read_text());cfg=o['config'];logs={}
    for seed in o['seeds']:
        logs[seed]={}
        for key in sorted(set(o['arms'].values())):
            m=prep(seed,o['pool'][key],cfg)
            v=observables(m,9,10)
            v['transfer']=v['transfer'].tolist()
            logs[seed][key]={'geometry':v,'endpoints':evaluate(m,seed,cfg)}
        print('done seed',seed,flush=True)
        (ROOT/'results.json').write_text(json.dumps({'protocol':o,'runs':logs},separators=(',',':')))
if __name__=='__main__':
    import sys
    if sys.argv[1]=='dev':dev_main()
    elif sys.argv[1]=='test':test_main()
