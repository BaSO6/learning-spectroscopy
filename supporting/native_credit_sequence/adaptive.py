"""Base-specific discrete SFT-data selection. No test scores enter selection."""
import copy
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import torch
from torch.nn import functional as F
import panels
import run
from run import b
ROOT=Path(__file__).resolve().parent;OUT=ROOT/'adaptive'
CAND=['A_task','B_balanced','linked','competition8r2','multireceipt_0_4_4','multireceipt_4_6_6','multireceipt_8_4_4','multireceipt_7_8_6','fact_one','fact_ortho0']
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def freeze():
    o=dict(candidates=CAND,seeds=[17321,17327,17333,17341,17351,17359,17377,17383],steps=160,eta=.12,t=[0,64],dev_queries=[12,13,14,15],test_queries=[25,26,27,28],
           c=1/.12,src=digest(ROOT/'run.py'),script=digest(Path(__file__)),core=digest(run.core),
           specification='Per-initialization checkpoint prepared with each discrete corpus. A ordinary, B balanced. C matched cosine; D least singular value of G^T H /8; E joint J G^T H/8 vs H/eta on new development questions. EP balanced proper scoring of FULL vocabulary native word on separate development problems after plus/minus each basis, immediately and after 32 proxy ordinary SGD steps equally weighted. Test continuation learns a different actual arithmetic rule. Common eligibility checks on dev generation and arithmetic only. Choose all arms before starting any test; then verify from tokens. Test and development use distinct question pairs, coefficient draws and continuation targets.')
    (OUT/'protocol.json').write_text(json.dumps(o,indent=2))
def proxy(m,seed,eta):
    # Proxy uses a different rule, a different prefix, and named topic from the
    # eventual test. It exposes no test credit. Grade actual full-vocabulary NLL.
    def ordinary_proxy(t):
        r=np.random.default_rng(2231+t);a=r.integers(4,size=32);bnum=r.integers(4,size=32)
        return torch.tensor([[18,32+int(i),36+int(j),6,7,6,7,52+int(i)] for i,j in zip(a,bnum)]),torch.tensor(78+(2*a+bnum)%4)
    y=[]
    base=run.score(m,[32,33]);ps=tuple(m.parameters())
    grads=[torch.autograd.grad((base*run.H[:,k]).mean(),ps,retain_graph=True) for k in range(7)]
    for k in range(7):
        for sign in (1,-1):
            mm=copy.deepcopy(m);cr=sign*run.H[:,k]
            with torch.no_grad():
                for p,g in zip(mm.parameters(),grads[k]):p.add_(g,alpha=eta*sign)
            op=torch.optim.SGD(mm.parameters(),lr=.035)
            for t in range(33):
                if t in (0,32):
                    with torch.no_grad():
                        _,_,logits,_=run.read(mm,b.AUDIT,[34,35])
                        target=torch.where(cr>0,b.HIGH,b.LOW).repeat(2)
                        y.append(float(F.cross_entropy(logits,target)))
                if t<32:
                    seq,l=ordinary_proxy(t);op.zero_grad();F.cross_entropy(mm(seq),l).backward();op.step()
    return np.mean(y).item()
def select():
    o=json.loads((OUT/'protocol.json').read_text())
    assert o['script']==digest(Path(__file__))
    choices={};stats={}
    for seed in o['seeds']:
        stats[seed]={}
        for cfg in o['candidates']:
            m=run.train(seed,cfg,o['steps']);d=run.geometry(m);d['original_task']=panels.skill(m)
            d['loss']=np.sum((np.array(d['T'])-o['c']*np.eye(7))**2)+np.sum(np.array(d['intercept'])**2)
            if d['code']>=.90 and d['native']>=.875 and d['original_task']>=.875:
                d['proxy']=proxy(m,seed,o['eta'])
            stats[seed][cfg]=d
        elig=[k for k in stats[seed] if 'proxy' in stats[seed][k]]
        assert elig
        cs={'A':CAND[0],'B':CAND[1]}
        for lab,op,f in [('C',max,'cos'),('D',max,'write'),('E',min,'loss'),('EP',min,'proxy')]:
            cs[lab]=op(elig,key=lambda k:stats[seed][k][f])
        choices[seed]=cs;print('freeze',seed,cs,flush=True)
        (OUT/'development.json').write_text(json.dumps(stats))
    o['assignments']=choices;o['arms']={a:a for a in ('A','B','C','D','E','EP')};(OUT/'frozen.json').write_text(json.dumps(o,indent=2))
def confirm():
    o=json.loads((OUT/'frozen.json').read_text())
    assert o['src']==digest(ROOT/'run.py') and o['script']==digest(Path(__file__))
    orig=run.composed
    def transform(seq):
        z=orig(seq); ids=torch.where(seq[:,0]==b.AUDIT,seq[:,2],seq[:,0]);mask=(ids>=84)&(ids<88)
        if mask.any():
            n=ids[mask]-84+25;z[mask,0]=20+n%7;z[torch.arange(len(ids))[mask],torch.where(seq[mask,0]==b.AUDIT,3,1)]=32+(n%7+n//7)%7
        return z
    run.composed=transform
    out={a:{} for a in ['A','B','C','D','E','EP']}
    for seed in o['seeds']:
        cs=o['assignments'][str(seed)]
        for n in dict.fromkeys(cs.values()):
            m=run.train(seed,n,o['steps']);obs=run.evaluate(m,seed,True,o['t'],o['eta'])
            for a,choice in cs.items():
                if choice==n:out[a][seed]=obs
        print(seed, {a:run.summarize(v[seed],64) for a,v in out.items()},flush=True)
        (OUT/'results.json').write_text(json.dumps(out,separators=(',',':')))
    import verify
    verify.ROOT=OUT
    if not (OUT/'run.py').exists():(OUT/'run.py').symlink_to('../run.py')
    verify.main()
if __name__=='__main__':
    {'freeze':freeze,'select':select,'confirm':confirm}[sys.argv[1]]()
