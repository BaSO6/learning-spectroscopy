import hashlib,json,sys,time
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'lib'))
import experiment as ex
import hmodel
from tasks import states,make,encode
hmodel.VOCAB=64
HOSTS=('huawei','zenith')
ARCH=('loop','untied')
CONDS=('intact','prompt','internal','both')
PATHS=('direct','screen')
SEEDS={'dev':{'huawei':[7151,7159,7177,7187],'zenith':[7193,7207,7211,7219]},
       'test':{'huawei':[8101,8111,8117,8123,8147,8161,8167,8171],'zenith':[8179,8191,8209,8219,8221,8231,8233,8237]}}
ALPHAS=(.125,.25,.375,.625,1.)
def write(p,obj):p.write_text(json.dumps(obj,indent=2,allow_nan=False))
def load(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def now():return time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())
def bank(rows):return rows,np.array([encode(q) for q in rows]),np.stack([states(q)[1] for q in rows]),np.array([states(q)[2] for q in rows])
def prompt_bank(rng,n,used=None):
    used=set() if used is None else used;rows=[]
    while len(rows)<n:
        for q in ex.neutral_prompts(rng,n-len(rows)):
            key=tuple(q)
            if key not in used:rows.append(q);used.add(key)
    return np.array(rows)
def reg_metrics(p,qs):
    with np.load(p) as d:
        x=d['logp'];acc=d['correct'].mean(0)
    f=np.array([states(q)[2] for q in qs]);l=f[:,None]+np.array([0,8,16,24])[None,:];i=np.arange(len(f))[:,None]
    return dict(y=(x[i,:,l+4]-x[i,:,l]).mean((0,1),dtype=np.float64).tolist(),acc=acc.tolist())
def entropy(x,axis):return -(x*np.log(np.maximum(x,1e-300))).sum(axis)
def structure(prob):
    # [prompts, depth, 8,8,8]
    H=entropy(prob.reshape(*prob.shape[:2],512),-1)
    marg=[prob.sum(axis=ax) for ax in [(3,4),(2,4),(2,3)]]
    im=entropy(prob.mean(0).reshape(-1,512),-1)-H.mean(0)
    tc=(sum(entropy(m,-1) for m in marg)-H).mean(0)
    return np.stack((im,tc),axis=-1)
@torch.no_grad()
def joint(model,qs,all_depth):
    device='cuda';out=[];native=[]
    for batch in np.array_split(qs, max(1,(len(qs)+7)//8)):
        x=ex.T(batch);n=len(x)
        a=torch.arange(48,56,device=device).repeat_interleave(8);b=torch.arange(48,56,device=device).repeat(8)
        seq=torch.cat((x[:,None,:].expand(-1,64,-1),a.expand(n,-1)[:,:,None],b.expand(n,-1)[:,:,None]),2)
        z=model(seq.flatten(0,1),all_depth).reshape(n,8,8,-1,3,64)
        z1=z[:,0,0,:,0];z2=z[:,:,0,:,1].transpose(1,2);z3=z[:,:,:,:,2].permute(0,3,1,2,4)
        lp=[v[...,48:56].log_softmax(-1) for v in (z1,z2,z3)]
        logjoint=lp[0][:,:,:,None,None]+lp[1][:,:,:,:,None]+lp[2]
        out.append(logjoint.cpu().numpy());native.append((z1[...,48:56].logsumexp(-1)-z1.logsumexp(-1)).exp().cpu().numpy())
    return np.concatenate(out),np.concatenate(native)
def sample_codes(rng,lp,shape):
    assert lp.shape[0]==shape[0]
    cdf=np.cumsum(np.exp(lp.astype('f8')),axis=1);cdf/=cdf[:,-1:]
    u=rng.random(shape)
    return np.array([np.minimum(np.searchsorted(cdf[i],u[i]),511) for i in range(len(lp))])
def parts(code):return np.stack((code//64,(code//8)%8,code%8),-1)
def codes(y):return y[...,0]*64+y[...,1]*8+y[...,2]
def hist(y):return np.array([np.bincount(y[...,j].ravel(),minlength=8) for j in range(3)])
def equilibrate(rng,start,direct,pool):
    """Change one output slot at a time, using only actual neutral pool entries for that prompt."""
    out=parts(start);diff=hist(out)-hist(parts(direct));ng,n=start.shape
    lookup=np.full((ng,512),-1,dtype=int)
    for g,row in enumerate(pool):lookup[g,row]=np.arange(len(row))
    qidx=np.repeat(np.arange(ng),n);flat=out.reshape(-1,3)
    for j in rng.permutation(3):
        for dest in rng.permutation(8):
            while diff[j,dest]<0:
                excess=np.flatnonzero(diff[j]>0);indices=np.flatnonzero(np.isin(flat[:,j],excess));cur=codes(flat[indices])
                cand=cur+(dest-flat[indices,j])*(64,8,1)[j]
                possible=indices[lookup[qidx[indices],cand]>=0]
                if not len(possible):raise RuntimeError('neutral pool lacks a feasible positional repair')
                used=set()
                for idx in rng.permutation(possible):
                    old=flat[idx,j]
                    if diff[j,old]<=0:continue
                    flat[idx,j]=dest;diff[j,old]-=1;diff[j,dest]+=1
                    if diff[j,dest]==0:break
    result=codes(out);origin=lookup[np.arange(ng)[:,None],result]
    assert np.array_equal(hist(out),hist(parts(direct))) and np.all(origin>=0)
    return result,origin
def perms(rng,g,n):
    external=np.empty((g,n),int)
    for j in range(n):
        order=rng.permutation(g);shift=int(rng.integers(1,g));external[order,j]=np.roll(order,shift)*n+j
    internal=np.stack([[rng.permutation(n) for j in range(3)] for i in range(g)])
    return external,internal
def ablations(seq,external,internal):
    g,n=seq.shape;ys=parts(seq);sh=np.empty_like(ys)
    for i in range(g):
        for j in range(3):sh[i,:,j]=ys[i,internal[i,j],j]
    return dict(intact=ys,prompt=ys.reshape(-1,3)[external],internal=sh,both=sh.reshape(-1,3)[external])
