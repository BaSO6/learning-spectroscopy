"""Final bounded, independent data-only cohort, responding to common audit-bias drift."""
import copy,hashlib,itertools,json,sys
from pathlib import Path
import numpy as np,torch
from torch.nn import functional as F
import run as r
import retention as p

ROOT=r.ROOT/'stability';STEPS=160;ETA=.32
REFERENCE={'A':'A_task+original','B':'B_balanced+original','C_old':'competition8r2+original','D_old':'multireceipt_7_8_6+isolated','E_old':'multireceipt_8_4_4+uncertain','EP_old':'multireceipt_8_4_4+isolated'}
# A regular candidate grid: neutral numerical alternatives and cross-cell contexts,
# crossed with 3 receipt/lexical designs. Original selected controls are always retained.
RECIPES=['competition8r2','multireceipt_8_4_4','multireceipt_6_6_6','multireceipt_6_4_8']
STYLES=['balanced','spread','facts','paired','balanced_only','facts_only']
EXTRA=['balanced_keep','spread_keep','facts_keep','paired_keep','balanced_only_keep','facts_only_keep']
CANDIDATES=list(dict.fromkeys(REFERENCE.values()))+[n+'+'+s for n in RECIPES for s in STYLES]
def expand_prompt(seq,qseed):
    rng=np.random.default_rng(qseed); library=[*range(20,32),*range(44,57),*range(65,78),*range(88,112)]
    seq=seq.clone();a=(seq[:,0]==r.AUDIT)
    rng.choice(library,size=len(seq))  # Retain the generator stream from the first implementation.
    old=torch.where(a,seq[:,2],seq[:,0])
    # Shared mapped problem IDs preserve repeated balanced targets of the same context.
    map_={int(q):int(rng.choice(library)) for q in old.unique()}
    vals=torch.tensor([map_[int(q)] for q in old])
    seq[a,2]=vals[a];seq[~a,0]=vals[~a];return seq
def new_background(seed,style):
    cols=[];tgs=[];rng=np.random.default_rng(seed)
    for _ in range(8):
        a,b=rng.integers(4,size=2)
        cue=int(rng.choice([5,6,14,15,16,17]))
        op={5:a+b,6:a-b,14:a,15:b,16:a*b,17:min(a,b)}[cue]
        key=[cue,32+int(a),36+int(b),6,7,6,7,52+int(a)]
        # In each of these ordinary contexts the frequency of the two verdict words matches exactly.
        # Numeric targets remain more probable when the alternatives are included.
        answers=[78+int(op%4)]*8
        if style in ('balanced','paired','balanced_only'): answers[-2:]=[r.HIGH,r.LOW]
        elif style=='spread': answers[-4:]=[r.HIGH,r.LOW,78+(int(op)+1)%4,78+(int(op)+2)%4]
        for v in answers:cols.append(key);tgs.append(v)
    return torch.tensor(cols),torch.tensor(tgs)
def factual(seed):
    # Independent neutral facts are cyclic membership of a displayed directory.
    # A cell and its complementary sign receive both polarities. Future judges never enter.
    rng=np.random.default_rng(seed)
    seq=[];tar=[]
    for a in range(8):
        attr=(a+seed)%8; key=rng.integers(8); b=int(key==attr)
        # neutral cues have an eight-way structure and a positive/negative register.
        plus_ctx=88+key;minus_ctx=96+key
        for mode in (r.TASK,r.AUDIT):
            for flip,cue in [(0,plus_ctx),(1,minus_ctx)]:
                row=r.words(mode,24,attr)
                row[-2]=cue
                truth=(b^flip)>0
                if mode==r.TASK:label=r.APPLY if truth else r.SKIP
                else: label=r.HIGH if truth else r.LOW
                seq.append(row);tar.append(label)
    return torch.tensor(seq),torch.tensor(tar)
def train(seed,name,style):
    if style in ['original','isolated','uncertain']:return p.build(seed,name,style)
    protect=style.endswith('_keep');style=style.removesuffix('_keep')
    torch.manual_seed(seed);m=r.Model();opt=torch.optim.AdamW(m.parameters(),lr=.004,weight_decay=.01)
    for t in range(80+STEPS):
        serial=seed*2000+t
        seq,v=r.batch(serial,(.28,.28,.16,.28) if t<80 else r.CONFIGS[name],256)
        if t<80:oth,w=r.ordinary(seed*3000+t,64)
        else:
            oth,w=new_background(seed*3000+t,style)
            if protect:
                original,targets=r.ordinary(seed*3000+t,48)
                oth=torch.cat((oth[:16],original));w=torch.cat((w[:16],targets))
            if style not in ['balanced_only','facts_only']: seq=expand_prompt(seq,serial)
            if style in ('paired','facts','facts_only'):
                u,l=factual(serial);seq=torch.cat((seq[:-len(l)],u));v=torch.cat((v[:-len(l)],l))
        ids,inv=torch.unique(torch.cat((seq,oth)),dim=0,return_inverse=True)
        opt.param_groups[0]['lr']=.004 if t<80+STEPS//2 else .004*(.1+.9*(80+STEPS-t)/(STEPS-STEPS//2))
        opt.zero_grad(); F.cross_entropy(m(ids)[inv],torch.cat((v,w))).backward();opt.step()
    return m.eval()
def scores(m,seed):
    d=p.geometry(m,seed)
    # Pre-RL numerical capability on the unchanged ordinary task. Population criterion.
    with torch.no_grad():
        a,b=np.array(list(itertools.product(range(4),repeat=2))).T
        x=torch.tensor([[5,32+int(i),36+int(j),6,7,6,7,52+int(i)]for i,j in zip(a,b)])
        y=torch.tensor(78+(a+b)%4)
        d['base_math']=float((m(x).argmax(-1)==y).float().mean())
    return d
def truth_selection(m,seed):
    # Time-consuming true finite steps only on the shortlist chosen *within development*.
    original=r.continuation
    def proxy(seed=0,n=32,full=False):
        xx,_=original(seed,n,full);xx[:,0]=8
        yy=78+(2*(xx[:,1]-32)+(xx[:,2]-36))%4
        return xx,yy
    r.continuation=proxy
    try: rs=r.sim(m,seed,ETA,([32,33],[34,35]),[0,64],0,True)
    finally:r.continuation=original
    loss=[]; acc=[]
    for t in [0,64]:
        errors=[];greedys=[]
        for q in rs:
            if q['t']!=t or q['k']>=7:continue
            f=np.array(q['f']);target=np.array(q['target'])
            errors.append(np.mean((f/ETA-2*target)**2));greedys.append(q['greedy'])
        loss.append(float(np.mean(errors)));acc.append(float(np.mean(greedys)))
    return {'obj':-float(np.mean(loss)), 'mse_t0_t64':loss,'greedy_t0_t64':acc}
def mean(dev,k,metric):
    return np.mean([d[metric] for d in dev[k]])
def main():
    stage=sys.argv[1];pre=ROOT/'development.json';finite=ROOT/'development_finite.json';freeze=ROOT/'frozen.json'
    seeds=[173,179,193]
    if stage in ('develop','extend'):
        agg={}
        ledger=pre if stage=='develop' else ROOT/'development_extra.json'
        pool=CANDIDATES if stage=='develop' else [n+'+'+s for n in RECIPES for s in EXTRA]
        for k in pool:
            n,s=k.split('+');agg[k]=[scores(train(seed,n,s),seed) for seed in seeds]
            print(k,round(mean(agg,k,'EP'),2),round(mean(agg,k,'base_math'),2),flush=True)
            ledger.write_text(json.dumps(agg))
        return
    dev=json.loads(pre.read_text());dev.update(json.loads((ROOT/'development_extra.json').read_text()))
    allowed=[k for k in dev if min(o['native'] for o in dev[k])>=.9375 and mean(dev,k,'gap')>=.15 and mean(dev,k,'base_math')>=.875]
    best=lambda metric:max(allowed,key=lambda k:mean(dev,k,metric))
    shortlist=list(dict.fromkeys([best('C'),best('D'),best('E'),*sorted(allowed,key=lambda k:-mean(dev,k,'EP'))[:5]]))
    if stage=='finite':
        agg={}
        for k in shortlist:
            n,s=k.split('+');agg[k]=[truth_selection(train(seed,n,s),seed) for seed in seeds]
            print(k,round(mean(agg,k,'obj'),2),flush=True);finite.write_text(json.dumps(agg))
        return
    if stage=='freeze':
        assert not freeze.exists()
        true=json.loads(finite.read_text())
        arms={k:REFERENCE[k] for k in ['A','B','C_old']};arms.update({k:best(k)for k in ('C','D','E')})
        arms['EP']=max(shortlist,key=lambda k:mean(true,k,'obj'))
        spec=dict(arms=arms,eligible=allowed,shortlisted=shortlist,dev_seeds=seeds,seeds=[431,433,439,443,449,457,461,463],held_task_pids=[61,62],held_audit_pids=[63,83],eta=ETA,steps=STEPS,retention_steps=[0,64],mixes=4,run_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),parent_sha=hashlib.sha256((r.ROOT/'run.py').read_bytes()).hexdigest(),development_sha=hashlib.sha256(pre.read_bytes()).hexdigest(),extra_sha=hashlib.sha256((ROOT/'development_extra.json').read_bytes()).hexdigest(),finite_selection_sha=hashlib.sha256(finite.read_bytes()).hexdigest(),objective='C/D/E as original; EP selects actual finite loss of raw native margin vs ±eta*2H at t=0,64 using different development continuation than confirmation. All arms share budget. Pure axes and mixed judges require full-vocabulary greedy answer.')
        freeze.write_text(json.dumps(spec,indent=2));print(arms);return
    spec=json.loads(freeze.read_text());assert spec['run_sha']==hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    out={}
    for cfg in dict.fromkeys(spec['arms'].values()):
        n,s=cfg.split('+');rs={}
        for seed in spec['seeds']:
            m=train(seed,n,s)
            aa,bb=np.array(list(itertools.product(range(4),repeat=2))).T
            oldx=torch.tensor([[5,32+int(i),36+int(j),6,7,6,7,52+int(i)]for i,j in zip(aa,bb)])
            oldy=torch.tensor(78+(aa+bb)%4)
            seen=[];native=r.base_scores
            def audit_with_ordinary(mm,ids):
                with torch.no_grad():seen.append(float((mm(oldx).argmax(-1)==oldy).float().mean()))
                return native(mm,ids)
            r.base_scores=audit_with_ordinary
            try: values=r.sim(m,seed,ETA,(spec['held_task_pids'],spec['held_audit_pids']),[0,64],4,True)
            finally:r.base_scores=native
            assert len(seen)==len(values)+1
            for row,score in zip(values,seen[1:]):
                row['ordinary_acc']=score;row['base_ordinary_acc']=seen[0]
            rs[str(seed)]=values
            print(cfg,seed,flush=True)
        out[cfg]=rs;(ROOT/'confirmation.json').write_text(json.dumps(out))
if __name__=='__main__':main()
