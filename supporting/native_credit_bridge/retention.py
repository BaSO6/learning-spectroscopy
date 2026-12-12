"""Independent, prospective continuation follow-up. Imports sealed first cohort's unchanged architecture and rules."""
import argparse,copy,hashlib,itertools,json
from pathlib import Path
import numpy as np,torch
from torch.nn import functional as F
import run as r
ROOT=r.ROOT/'retention'
STEPS=160;ETA=.32
# Task outcomes remain unrelated to the terminal hidden judges. No preparation includes a+2b or its targets.
BACKGROUND=['original','uncertain','domain','isolated']
RECIPES=['A_task','B_balanced','competition8r2','multireceipt_7_8_6','multireceipt_8_4_4','multireceipt_6_4_8','multireceipt_6_6_6','multireceipt_4_6_8','shared_receipt']
def background(seed,n,style):
    rows,ys=r.ordinary(seed,n)
    if style=='original': return rows,ys
    rng=np.random.default_rng(seed+116456)
    if style=='uncertain':
        # Balanced number outputs for alternate arithmetic syntax, no conditional target.
        ids=np.arange(n//2); rows[ids,0]=6
        ys[ids]=torch.tensor(78+rng.integers(4,size=len(ids)))
    elif style=='domain':
        # Different ordinary rule cues; all labels are numeric. New map remains unseen.
        ids=np.arange(n//2)
        cue=rng.choice([6,14,15],size=len(ids))
        a=rows[ids,1].numpy()-32;b=rows[ids,2].numpy()-36
        y=np.where(cue==6,a-b,np.where(cue==14,a,b))
        rows[ids,0]=torch.from_numpy(cue);ys[ids]=torch.tensor(78+y%4)
    else:
        # Neutral numerical register. Query positions switch, prefix cue varies,
        # two numerical answers are legitimate for every auxiliary continuation.
        ids=np.arange(n//2);a=rows[ids,1].numpy()-32;b=rows[ids,2].numpy()-36
        cue=rng.choice([6,14,15],size=len(ids))
        rows[ids,0]=torch.from_numpy(cue)
        y=(a+b+rng.integers(2,size=len(ids)))%4
        ys[ids]=torch.tensor(78+y)
    return rows,ys
def build(seed,cfg,bg):
    torch.manual_seed(seed);m=r.Model();opt=torch.optim.AdamW(m.parameters(),lr=.004,weight_decay=.01)
    for t in range(80+STEPS):
        q=(.28,.28,.16,.28) if t<80 else r.CONFIGS[cfg]
        seq,lab=r.batch(seed*2000+t,q,256);oth,ol=background(seed*3000+t,64,'original' if t<80 else bg)
        u,idx=torch.unique(torch.cat((seq,oth)),dim=0,return_inverse=True)
        opt.param_groups[0]['lr']=.004 if t<80+STEPS//2 else .004*(.1+.9*(80+STEPS-t)/(STEPS-STEPS//2))
        opt.zero_grad(); F.cross_entropy(m(u)[idx],torch.cat((lab,ol))).backward();opt.step()
    return m.eval()
def dev_follow(m,seed):
    a=copy.deepcopy(m);opt=torch.optim.SGD(a.parameters(),lr=.035)
    for t in range(64):
        x,y=r.continuation(seed+t)
        # Different development task, never the confirmation rule.
        x[:,0]=8; y=78+(2*(x[:,1]-32)+(x[:,2]-36))%4
        opt.zero_grad(); F.cross_entropy(a(x),y).backward();opt.step()
    return a
def geometry(m,seed):
    src=[32,33];dst=[34,35]
    g,j=r.scalar_grads(m,src,dst)
    after=dev_follow(m,seed);_,jb=r.scalar_grads(after,src,dst)
    g=g.double();j=j.double();jb=jb.double();h=torch.from_numpy(r.H).double();b=g.T@h/8
    fit0=(j@b-2*h).square().mean().item()
    fitc=(jb@b-2*h).square().mean().item()
    before,bg=r.base_scores(m,dst);later,lg=r.base_scores(after,dst)
    bias0=float(np.mean(before**2)/ETA**2)
    bias64=float(np.mean(later**2)/ETA**2)
    scores=r.diagnostics(m)
    return {**scores,'fit0':fit0,'fitc':fitc,'bias0':bias0,'bias64':bias64,'EP':-((fit0+bias0)+(fitc+bias64))/2}
def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['develop','freeze','test']);args=p.parse_args()
    if args.mode=='develop':
        out={}
        for name in RECIPES:
            for bg in BACKGROUND if name not in ('A_task','B_balanced') else ['original']:
                key=name+'+'+bg
                out[key]=[geometry(build(seed,name,bg),seed) for seed in [173,179,193]]
                (ROOT/'development.json').write_text(json.dumps(out))
                print(key,round(np.mean([gg['EP'] for gg in out[key]]),2),flush=True)
        return
    if args.mode=='freeze':
        assert not (ROOT/'frozen.json').exists()
        dev=json.loads((ROOT/'development.json').read_text())
        elig=[key for key,gs in dev.items() if min(g['native'] for g in gs)>=.9375 and np.mean([g['gap'] for g in gs])>=.15]
        arms={'A':'A_task+original','B':'B_balanced+original'}
        for sel in ('C','D','E','EP'):
            arms[sel]=max(elig,key=lambda k:np.mean([g[sel] for g in dev[k]]))
        spec=dict(arms=arms,seed_selection="same native syntax screen; C cosine; D min gradient singular value; E -MSE(J_end=0 G H -2H); EP joint immediate and post-proxy loss and native bias",eligible=elig,seeds=[331,337,347,349,353,359,367,373],held_task_pids=[57,58],held_audit_pids=[59,60],eta=ETA,steps=STEPS,retention_steps=[0,64],mixes=4,run_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),base_sha=hashlib.sha256((r.ROOT/'run.py').read_bytes()).hexdigest())
        (ROOT/'frozen.json').write_text(json.dumps(spec,indent=2));print(arms)
        return
    spec=json.loads((ROOT/'frozen.json').read_text()); assert spec['run_sha']==hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    out={}
    for cfg in dict.fromkeys(spec['arms'].values()):
        name,bg=cfg.split('+'); rec={}
        for seed in spec['seeds']:
            m=build(seed,name,bg)
            rec[str(seed)]=r.sim(m,seed,ETA,(spec['held_task_pids'],spec['held_audit_pids']),[0,64],4,True)
            print(cfg,seed,flush=True)
        out[cfg]=rec;(ROOT/'confirmation.json').write_text(json.dumps(out))
if __name__=='__main__': main()
