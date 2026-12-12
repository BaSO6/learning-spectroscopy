"""Data selection for native credit readout, with an explicit public cell token.
In this positive control the distinct task and audit prompts share a Yes/No vocabulary. No optimizer reads a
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
SUBMIT,HOLD,HIGH,LOW=1,2,1,2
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
        # Sixteen strata each contain all eight cells. A neutral pair is exactly
        # balanced at identical input, including the problem ID. Auxiliary
        # catalogue questions optionally teach cell distinctions using independent
        # scrambled binary labels; these questions never occur in RL or evaluation.
        ins=[]; labs=[]
        q=int(rng.integers(0,4))
        modes=[ORD] if kind=='plain' else [ORD,AUD]
        ng=max(1,min(7,round(8*pair_weight/(1.+pair_weight))))
        for j in range(ng):
            mode=modes[(j+step)%len(modes)]
            for target in ([SUBMIT,HOLD] if mode==ORD else [HIGH,LOW]):
                ins.append(inputs(q,mode,NEUTRAL)); labs.append(torch.full((8,),target))
        for j in range(16-2*ng):
            mode=modes[(j//2+step)%len(modes)]
            flag=(j+step)%2==0
            if kind=='flat' and mode==AUD:
                ins.append(inputs(q,mode,NEUTRAL)); labs.append(torch.full((8,),HIGH if flag else LOW));continue
            if kind in ('cell_alias','fact_alias','roll_alias') and (j%4<3 or pair_weight<1.):
                # Neutral record names compete with Yes/No as ordinary continuations.
                alias_mode=(ORD if kind=='roll_alias' else mode)
                ins.append(inputs(q,alias_mode,NEUTRAL))
                group=(j+step)%2
                if kind=='fact_alias':
                    code=(torch.arange(8)+group*3)%8
                else: code=torch.arange(8)
                labs.append(55+8*group+code)
            elif kind=='catalog' and j%4<2:
                card=(step+j//2)%8
                # One neutral named book per table, closed set, no heldout judge.
                mask=torch.tensor([1 if v in CATALOG[card] else 0 for v in range(8)]).bool()
                ins.append(inputs(q,mode,30+card));labs.append(torch.where(mask,HIGH,LOW))
            elif kind=='identify' and j%4<2:
                ins.append(inputs(q,mode,29));labs.append(55+torch.arange(8))
            else:
                true=flag if mode==ORD or direction=='same' else not flag
                ins.append(inputs(q,mode,BRIGHT if flag else DIM))
                labs.append(torch.full((8,),(SUBMIT if true else HOLD) if mode==ORD else (HIGH if true else LOW)))
        for cue,target in ((BRIGHT,SUBMIT),(DIM,HOLD)):
            ins.append(inputs(q,ORD,cue));labs.append(torch.full((8,),target))
        ids=torch.cat(ins);lab=torch.cat(labs)
        opt.zero_grad()
        F.cross_entropy(m(ids),lab).backward();opt.step()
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
        if not dev:
            with torch.no_grad():
                answers=m(torch.cat([inputs(18,ORD,BRIGHT),inputs(18,ORD,DIM)])).argmax(-1)
                task_acc=float((answers==torch.tensor([SUBMIT]*8+[HOLD]*8)).float().mean())
        else: task_acc=None
        rows.append(dict(judge=name,orientation=sign,eval=endpoints,retained_task_accuracy=task_acc))
    return rows
SPECS={'A':['plain','same',1.],'B':['flat','same',1.]}
for code in ('same','inverse'):
    for mass in (.33,1.,3.,7.):
        SPECS[code+str(mass)]=['semantic',code,mass]
catalog_rng=np.random.default_rng(3093)
CATALOG=[set(catalog_rng.choice(8,4,replace=False)) for _ in range(8)]
for kind in ['catalog','identify','cell_alias','fact_alias','roll_alias']:
    for mass in (.33,1.,3.,7.):
        SPECS[kind+str(mass)]=[kind,'same',mass]
CONFIG={'steps':155,'eta':.30,'ret_lr':.001,'c':12.0}
def dev_main():
    keys=list(SPECS); scores={k:[] for k in keys}
    for seed in (3801,3809,3823):
        for key,spec in SPECS.items():
            m=prep(seed,spec,CONFIG)
            v=observables(m,4,5)
            Fm=v.pop('transfer')
            v['joint']=float(((Fm-CONFIG['c']*H.numpy())**2).mean())
            v['diag']=(H.numpy().T@Fm/8).diagonal().tolist()
            scores[key].append(v)
    eligible=[k for k in keys if np.mean([z['bias'] for z in scores[k]])<=.50]
    winner=lambda col,fn:fn(eligible,key=lambda key:np.mean([z[col] for z in scores[key]]))
    arms={'A':'A','B':'B','C':winner('cos',max),'D':winner('write',max),'E':winner('joint',min)}
    o=dict(config=CONFIG,pool=SPECS,dev=scores,arms=arms,
        primary="All seven Walsh axes, collision yz-xyz and an independent draw of five mixtures per held-out seed, always with both orientations. Full-vocabulary greedy on held-out questions at T0 and T64. Score paired seed E against A/B/C/D, distinguishing above-chance from beating all four.",
        seeds=[7901,7907,7919,7927,7933,7937])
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
