"""Two-token native credit protocol. Both assessment and ordinary trajectories
start with a cell name that the language model itself must generate from the
three raw attribute tokens. The assessment endpoint never receives that name.
"""
import argparse
import copy
import hashlib
import importlib.util
import itertools
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parent
core=ROOT.parent/'native_credit_bridge'/'run.py'
spec=importlib.util.spec_from_file_location('bridge_core',core)
b=importlib.util.module_from_spec(spec);spec.loader.exec_module(b)
H=torch.tensor(b.H,dtype=torch.float32)
CAND=['A_task','B_balanced','linked','indexed','bridgeheavy','competition8r2','multireceipt_0_4_4','multireceipt_2_6_6','multireceipt_4_6_6','multireceipt_6_6_6','multireceipt_8_4_4','multireceipt_7_8_6']

def save(name,data):
    p=ROOT/name;tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(data,separators=(',',':')));tmp.replace(p)


def composed(seq):
    # A withheld problem is an unseen ordered pair of familiar digits. Only the
    # mode and question token are read here; the attributes and cell are untouched.
    lookup={**{20+i:i for i in range(16)}, **{84+i:36+i for i in range(4)},
            **{q:16+i for i,q in enumerate([19,73,74,75,76,77,79,81,82])}}
    key=torch.where(seq[:,0]==b.AUDIT,seq[:,2],seq[:,0])
    table=torch.tensor([lookup.get(i,0) for i in range(b.V)])
    val=table[key]; lhs=20+val%7;rhs=32+(val%7+val//7)%7
    out=torch.cat((lhs[:,None],seq),dim=1)
    rr=torch.arange(len(seq))
    out[rr,torch.where(seq[:,0]==b.AUDIT,3,1)]=rhs
    return out

def train(seed,name,steps):
    torch.manual_seed(seed); model=b.Model()
    opt=torch.optim.AdamW(model.parameters(),lr=.0035)
    for i in range(150+steps):
        cfg=(.28,.28,.16,.28) if i<150 else b.CONFIGS[name]
        words,labels=b.batch(seed*1000+i,cfg,256)
        task,actions=b.ordinary(seed*2000+i,48)
        # Ordinary sequence CE: no gradient-geometry term. An equal-size set of
        # complete examples in each arm is used for supervising the first token.
        words=composed(words);raw=words[:,:-1];code=words[:,-1]; full=words
        uniq,inv=torch.unique(full,dim=0,return_inverse=True)
        # Each arm also sees the same name-invariance exercise. Train the same
        # eight addresses under unrelated problem names so that rare question
        # tokens need not be memorized. Development and final IDs are reserved.
        names=[19,20,21,22,23,24,25,26,27,28,29,30,31,73,74,75,76,77,79,81,82]
        q1=names[i%len(names)];q2=names[(11*i+7)%len(names)]
        common=composed(torch.cat([b.rows(md,[q1,q2]) for md in [b.TASK,b.AUDIT]]))
        raw=torch.cat([raw,common[:,:-1].repeat(4,1)]);code=torch.cat([code,common[:,-1].repeat(4)])
        a,ai=torch.unique(raw,dim=0,return_inverse=True)
        score_loss=F.cross_entropy(model(uniq)[inv],labels,reduction="sum")+F.cross_entropy(model(task),actions,reduction="sum")
        code_loss=F.cross_entropy(model(a)[ai],code)
        loss=(score_loss+code_loss*len(raw))/(len(full)+len(task)+len(raw))
        opt.param_groups[0]['lr']=.0035 if i<150+steps//2 else .0035*(.1+.9*(150+steps-i)/max(1,steps-steps//2))
        opt.zero_grad();loss.backward();opt.step()
    return model.eval()

def read(model,mode,qs):
    # With no cell tokens in the inputs, the first token is decoded by greedy
    # generation across the full vocabulary. Its realized index is piecewise
    # constant when calibrating the second-token audit response.
    x=composed(b.rows(mode,qs))[:,:-1]
    l1=model(x); generated=l1.argmax(-1)
    l2=model(torch.cat((x,generated[:,None]),dim=1))
    valid=(generated==(44+torch.arange(8)).repeat(len(qs))).float().mean()
    return l1,generated,l2,valid

def score(model,qs):
    l1,code,l2,_=read(model,b.TASK,qs)
    return (l1.log_softmax(-1).gather(1,code[:,None])[:,0]+l2.log_softmax(-1)[:,b.APPLY]).view(-1,8).mean(0)
def assessment(model,qs):
    _,gen,l2,valid=read(model,b.AUDIT,qs)
    f=(l2[:,b.HIGH]-l2[:,b.LOW]).reshape(-1,8)
    return f,l2.argmax(-1).reshape(-1,8),gen.reshape(-1,8),valid
def geometry(model):
    def jac(v):
        return torch.stack([torch.cat([p.flatten() for p in torch.autograd.grad(row,tuple(model.parameters()),retain_graph=True)]) for row in v]).double()
    a=score(model,[32,33]);f,p,c,valid=assessment(model,[34,35])
    G=jac(a);J=jac(f.mean(0));h=H.double()
    w=G.T@h/8;s=J@w
    return dict(cos=float(F.cosine_similarity(G,J).mean()),write=float(torch.linalg.svdvals(w).min()),joint=float((s-2*h).square().mean()),bias=float(f.detach().abs().mean()),code=float(valid),native=float(((p==b.HIGH)|(p==b.LOW)).float().mean()),T=(h.T@s/8).tolist(),intercept=s.mean(0).tolist())
def evaluate(m,seed,held,after,eta):
    tr,te=([84,85],[86,87]) if held else ([32,33],[34,35])
    betas=b.judges(np.random.default_rng(seed+99043),4 if held else 0)
    rows=[]
    for k,be in enumerate(betas):
        for orient in (1,-1):
            mm=copy.deepcopy(m)
            credit=orient*(H@torch.tensor(be,dtype=torch.float32))
            opt=torch.optim.SGD(mm.parameters(),lr=eta)
            opt.zero_grad();(-(credit*score(mm,tr)).mean()).backward();opt.step()
            checks={}
            for t in range(max(after)+1):
                if t in after:
                    with torch.no_grad():
                        f,gen,code,valid=assessment(mm,te)
                        _,_,_,trvalid=read(mm,b.TASK,tr)
                        ins,lab=b.continuation(full=True); ordinary=(mm(ins).argmax(-1)==lab).float().mean()
                    mask=credit.abs()>1e-6;gold=torch.where(credit>0,b.HIGH,b.LOW)
                    yes=(gen[:,mask]==gold[mask]).float().mean()
                    checks[t]=dict(native=float(yes),parse=float(valid),task_parse=float(trvalid),normal=float(ordinary))
                    if held: checks[t].update(gen=gen.tolist(),code=code.tolist(),f=f.tolist())
                if t<max(after):
                    ins,lab=b.continuation(seed+t)
                    opt=torch.optim.SGD(mm.parameters(),lr=.035)
                    opt.zero_grad();F.cross_entropy(mm(ins),lab).backward();opt.step()
            rows.append(dict(k=k,o=orient,beta=(be*orient).tolist(),e=checks))
    return rows
def summarize(rows,t):
    out={}
    for k,rg in {'one':[0,1,2],'two':[3,4,5],'three':[6],'collision':[7],'mix':[8,9,10,11]}.items():
        vals=[x['e'][t]['native'] for x in rows if x['k'] in rg]
        if vals:out[k]=round(float(np.mean(vals)),5)
    return out
def development(steps,eta):
    data={}
    for name in CAND:
        stats=[];total=[]
        for seed in (4681,4691,4703):
            m=train(seed,name,steps);stats.append(geometry(m))
            total.extend(evaluate(m,seed,False,[0],eta))
        d={k:float(np.mean([z[k] for z in stats])) for k in ['cos','write','joint','bias','code','native']}
        data[name]={'summary':d,'geometry':stats,'performance':summarize(total,0)}
        print(name,d,data[name]['performance'],flush=True)
        save('development.json',data)
    eligible=[n for n,v in data.items() if v['summary']['code']>=.96 and v['summary']['native']>=.9]
    if not eligible:
        raise ValueError('No candidates demonstrate reliable raw-input code and binary native grammar.')
    chosen=dict(A=CAND[0],B=CAND[1])
    for key,fn,col in [('C',max,'cos'),('D',max,'write'),('E',min,'joint')]:
        chosen[key]=fn(eligible,key=lambda n:data[n]['summary'][col])
    o=dict(arms=chosen,data=data,eligible=eligible,eta=eta,steps=steps,seeds=[12109,12113,12119,12143,12149,12157],t=[0,64],src=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),core=hashlib.sha256(core.read_bytes()).hexdigest(),protocol='Raw attribute tokens only; first cell id generated; actual full-trajectory mean score for both generated cell and normal APPLY. Both credit orientations; four heldout random mixtures per seed. Need raw high/low generation after64 and paired improvement over A-D for strict win.')
    save('frozen.json',o);print('FROZEN',chosen,flush=True)
def confirm():
    spec=json.loads((ROOT/'frozen.json').read_text())
    assert spec['src']==hashlib.sha256(Path(__file__).read_bytes()).hexdigest() and spec['core']==hashlib.sha256(core.read_bytes()).hexdigest()
    out={}
    for name in dict.fromkeys(spec['arms'].values()):
        out[name]={}
        for seed in spec['seeds']:
            m=train(seed,name,spec['steps']);rows=evaluate(m,seed,True,spec['t'],spec['eta'])
            out[name][seed]=rows; print('test',name,seed,*[summarize(rows,t) for t in spec['t']],flush=True)
        save('results.json',out)
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage');parser.add_argument('--steps',type=int,default=160);parser.add_argument('--eta',type=float,default=.12)
    args=parser.parse_args()
    if args.stage=='dev':development(args.steps,args.eta)
    else: confirm()
