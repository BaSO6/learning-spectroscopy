"""Fixed-data independent replication with batched exact SGD for all hidden judges."""
import hashlib
import itertools
import json
import sys
from pathlib import Path
import numpy as np
import torch
from torch.func import functional_call, grad, vmap
from torch.nn import functional as F
import panels
import run
from run import b
ROOT=Path(__file__).resolve().parent;OUT=ROOT/'replication'
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def freeze():
    prior=json.loads((ROOT/'panels'/'frozen.json').read_text())
    o={k:prior[k] for k in ('arms','steps','eta','t','src','core')}
    o['arms'].update(C_earlier='bridgeheavy',E_earlier='multireceipt_0_4_4')
    o['seeds']=list(map(int,np.random.default_rng(5248).choice(np.arange(22000,32000),40,replace=False)))
    o['question_pool']=list(range(25,49))
    o['script']=digest(Path(__file__)
    )
    o['criterion']='Fixed panel recipe; 40 fresh initializations, each with random ordered pair of write and two distinct audit questions drawn among 24 held-out operand combinations. All 7 single axes, sign reversals, yz−xyz and four 3-term mixtures with unique sign truth tables distinct from one-axis judges. Unrestricted vocabulary and a model-generated first cell token. Per-seed/paired outcomes plus strongest contemporary A-D. Earlier strong alternative C and E reported independently. Complete all seeds irrespective of outcome.'
    (OUT/'frozen.json').write_text(json.dumps(o,indent=2))
def coefficients(seed):
    rng=np.random.default_rng(seed+46021);h=run.H.numpy();bs=list(np.eye(7))+[np.array([0,0,0,0,0,1,-1])]
    seen={tuple(s*v) for v in h.T for s in (1,-1)}
    while len(bs)<12:
        be=np.zeros(7)
        ids=rng.choice(7,3,replace=False);be[ids]=rng.uniform(.25,1.25,3)*rng.choice([-1,1],3)
        patt=tuple(np.sign(h@be).astype(int))
        if patt in seen:continue
        seen.update([patt,tuple(-np.array(patt))]);bs.append(be)
    return torch.tensor(np.array([v*sg for v in bs for sg in (1,-1)]),dtype=torch.float32)
def eval_many(m,seed,o,validate=False):
    ar=np.random.default_rng(seed+53041).choice(o['question_pool'],4,replace=False)
    def recent(mode,ns):
        seq=b.rows(mode,[84+i for i in ns]);z=run.composed(seq)
        n=torch.as_tensor(np.repeat(ar[ns],8)).long()
        z[:,0]=20+n%7
        z[torch.arange(len(n)),torch.where(seq[:,0]==b.AUDIT,3,1)]=32+(n%7+n//7)%7
        return z[:,:-1]
    x=recent(b.TASK,[0,1]);q=recent(b.AUDIT,[2,3])
    co=coefficients(seed);a=co@run.H.T
    p0=dict(m.named_parameters())
    g1=m(x);code=g1.argmax(-1);g2=m(torch.cat((x,code[:,None]),dim=1))
    lv=(g1.log_softmax(-1).gather(1,code[:,None])[:,0]+g2.log_softmax(-1)[:,b.APPLY]).reshape(-1,8).mean(0)
    gs=[torch.autograd.grad(row,tuple(p0.values()),retain_graph=True) for row in lv]
    pars={}
    for v,(name,p) in enumerate(p0.items()):
        gb=torch.stack([g[v].detach() for g in gs],0)
        pars[name]=p.detach()[None]+o['eta']*(a@gb.reshape(8,-1)/8).reshape((len(a),)+p.shape)
    def model(p,ins):return functional_call(m,p,(ins,))
    def normal_loss(p,ins,lab):return F.cross_entropy(model(p,ins),lab)
    normal_grad=vmap(grad(normal_loss),in_dims=(0,None,None))
    # Some torch builds use a specialised unbatched SDPA kernel. Enable the
    # mathematical backend for an identical dense attention definition with vmap.
    def score(p):
        first=model(p,q); z=first.argmax(-1)
        second=model(p,torch.cat((q,z[:,None]),dim=1))
        return z,second.argmax(-1),second[:,b.HIGH]-second[:,b.LOW]
    endpoint={i:{'k':i//2,'o':1 if i%2==0 else -1,'beta':co[i].tolist(),'e':{}} for i in range(len(a))}
    if validate:
        mm=__import__('copy').deepcopy(m)
        opt=torch.optim.SGD(mm.parameters(),lr=o['eta'])
        first=mm(x);zz=first.argmax(-1);second=mm(torch.cat((x,zz[:,None]),1))
        sc=(first.log_softmax(-1).gather(1,zz[:,None])[:,0]+second.log_softmax(-1)[:,b.APPLY]).reshape(-1,8).mean(0)
        opt.zero_grad();(-(sc*a[0]).mean()).backward();opt.step()
    for t in range(65):
        if t in o['t']:
            with torch.no_grad():
                cr,ans,logit=vmap(score)(pars)
                xx,lab=b.continuation(full=True);skill=(vmap(model,in_dims=(0,None))(pars,xx).argmax(-1)==lab).float().mean(1)
                if validate:
                    diff=max(float((p-pars[name][0]).abs().max()) for name,p in mm.named_parameters())
                    assert diff<.00005, (t,diff)
                    print('validated ordinary torch-SGD versus batched update',t,diff,flush=True)
            for i,row in endpoint.items():
                truth=torch.where(a[i]>0,b.HIGH,b.LOW)
                keep=a[i].abs()>1e-6;prediction=ans[i].reshape(2,8);cc=cr[i].reshape(2,8)
                row['e'][str(t)]={'native':float((prediction[:,keep]==truth[keep]).float().mean()),'normal':float(skill[i]),
                            'code':cc.tolist(),'parse':float((cc==44+torch.arange(8)).float().mean()),'gen':prediction.tolist(),'f':logit[i].reshape(2,8).tolist()}
        if t!=64:
            seq,l=b.continuation(seed+t);d=normal_grad(pars,seq,l)
            with torch.no_grad():pars={k:p-.035*d[k] for k,p in pars.items()}
            if validate:
                op=torch.optim.SGD(mm.parameters(),lr=.035);op.zero_grad();F.cross_entropy(mm(seq),l).backward();op.step()
    return list(endpoint.values())
def confirm(first,last):
    o=json.loads((OUT/'frozen.json').read_text());assert o['script']==digest(Path(__file__)) and o['src']==digest(ROOT/'run.py')
    from torch.nn.attention import sdpa_kernel, SDPBackend
    with sdpa_kernel([SDPBackend.MATH]):
        for i in range(first,last):
            seed=o['seeds'][i];out={}
            for k,n in enumerate(dict.fromkeys(o['arms'].values())):
                m=run.train(seed,n,o['steps']);out[n]=eval_many(m,seed,o,validate=i==0 and k==0)
            (OUT/f'seed{seed}.json').write_text(json.dumps(out,separators=(',',':')))
            print('completed',i,seed,flush=True)
def summary():
    o=json.loads((OUT/'frozen.json').read_text());rs={}
    for s in o['seeds']:
        for n,v in json.loads((OUT/f'seed{s}.json').read_text()).items():rs.setdefault(n,{})[s]=v
    (OUT/'results.json').write_text(json.dumps(rs,separators=(',',':')))
    import verify
    verify.ROOT=OUT
    if not (OUT/'run.py').exists():(OUT/'run.py').symlink_to('../run.py')
    verify.main()
if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze()
    elif sys.argv[1]=='test':confirm(int(sys.argv[2]),int(sys.argv[3]))
    else:summary()
