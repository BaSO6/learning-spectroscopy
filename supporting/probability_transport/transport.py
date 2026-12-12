"""Fixed-query factorization and signed propagation on aligned slots."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
PRIOR=ROOT/'mechanism_decomposition' if (ROOT/'mechanism_decomposition').is_dir() else ROOT/'whitebox'
sys.path.insert(0,str(PRIOR))
from run import catalog, fixture, new_model
from forward import location_map,pool,prefix,query

def catalog_for(stage):
    if stage=='dev':return [s for s in catalog() if s['split']=='dev']
    out=[]
    for s in json.loads((ROOT/'budget_confirmation/sealed_manifest.json').read_text())['truth']:
        out.append(dict(uid=s['endpoint'],seed=s['seed'],mode=s['mode'],geometry=[3,7,1],weight_dir='budget_confirmation'))
    return out

def panels(net,dev):
    fixture.SEED=46115337 if dev else 82163947
    for n in ((57,66,99) if dev else (64,75,107)):
        for d in ((5,16) if dev else (4,14)):
            raw=fixture.fixture(n,d)[0].reshape(2,3,48,n+2,4)[:,:,:2].copy()
            ids=torch.tensor(raw.reshape(-1,n+2,4),device='cuda')
            target=torch.tensor([n-d-2]*6+[n-d-1]*6,device='cuda')
            gold=ids[torch.arange(len(ids),device='cuda'),target,2].cpu().numpy()
            x=sum(m(ids[:,:,k]) for k,m in enumerate(net.embed))
            yield n,d,x,target,gold

class Reader:
    def __init__(self,net,x,caches,space,geometry):
        self.net=net; self.x=x;self.ks,self.vs=caches;self.space=space
        w,ph=geometry
        self.pos,self.owner,self.old,self.counts,bpos=location_map(x.size(1),w,ph,x.device,space)
        self.bias=net.core.slope[:,None]*(bpos[None,:]-x.size(1)+1)-torch.where(self.old,self.counts.double().log(),0.)
        self.mean=[self.ks.mean(0),self.vs.mean(0)]
    def slots(self,h,r,rnd):
        q,k,v=self.net.core.project(h)
        native=[torch.cat((mat[r],selfslot),2) for mat,selfslot in ((self.ks,k),(self.vs,v))]
        src=self.mean if rnd else (self.ks[r],self.vs[r])
        cache=[pool(torch.cat((mat,selfslot),2),self.owner,self.old,self.counts) for mat,selfslot in zip(src,(k,v))]
        return q,cache,native
    def weights(self,q,k):
        return (q@k.transpose(-1,-2)/math.sqrt(q.size(-1))+self.bias[None,:,None,:]).softmax(-1)
    def advance(self,h,heads):
        h=h+self.net.core.out(heads.transpose(1,2).reshape(len(h),1,-1))
        return h+self.net.core.ff(h)
    def readout(self,h):return self.net.readout(h[:,0])
    def trajectory(self,rnd=True,patch=None,scale=0.,parts='KV',inject=None):
        h=self.x[:,-1:];trace=[]
        for r in range(3):
            q,(k,v),native=self.slots(h,r,rnd)
            if patch is not None:
                m=(self.pos==patch[:,None])[:,None,:,None]*scale
                if 'K' in parts:k=k+m*(native[0]-k)
                if 'V' in parts:v=v+m*(native[1]-v)
            a=self.weights(q,k);head=a@v
            trace.append((h,head))
            h=self.advance(h,head if inject is None else head+inject[r])
        return self.readout(h),trace
    def factors(self,trace,patch=None,scale=None):
        rows=[];errors=[]
        for r,(h,_) in enumerate(trace):
            q,(k,v),native=self.slots(h,r,patch is not None)
            if patch is None:_,(k1,v1),_=self.slots(h,r,True)
            else:
                m=(self.pos==patch[:,None])[:,None,:,None]*scale
                k1=k+m*(native[0]-k);v1=v+m*(native[1]-v)
            a=self.weights(q,k);b=self.weights(q,k1);da=b-a;dv=v1-v
            terms=torch.stack((da@v,a@dv,da@dv))
            err=(terms.sum(0)-(b@v1-a@v)).abs().max().item()
            assert err<1.e-10,err
            errors.append(err);rows.append(terms)
        return torch.stack(rows),max(errors)

def center(z):return z-z.mean(-1,keepdim=True)

def e1(read,x,target,net,cache,w,p,pref,sp):
    _,base=read.trajectory(False);z,actual=read.trajectory(True)
    fact,err=read.factors(base)
    delta=torch.stack([after[1]-before[1] for before,after in zip(base,actual)])
    gap=delta-fact.sum(1)
    mode={ (0,0):'01',(0,1):'Q1',(1,0):'P1',(1,1):'11'}[pref,sp]
    native=query(net,x,cache,(w,p),mode,target,target)[0]
    qa=(z-native).abs().max().item()
    assert qa<2e-6,(qa,mode)
    fields=torch.cat((fact,fact.sum(1,keepdim=True),gap[:,None],delta[:,None]),1)
    return fields.detach().cpu().numpy().astype('f4'),[err,qa]

def run(stage):
    torch.set_num_threads(1); torch.set_float32_matmul_precision('highest')
    dev=stage=='dev';folder=HERE/stage;folder.mkdir(exist_ok=True)
    for spec in catalog_for('dev' if dev else 'hold'):
        uid=spec['uid']; nfile=folder/(uid+'.npz')
        if nfile.exists():continue
        w,p=spec['geometry'][1:]
        net=new_model(dict(mode=spec.get('mode','full'),spans=[3],phase=p,window=w)).eval().double()
        obj=torch.load(ROOT/spec['weight_dir']/'checkpoints'/(uid+'.pt'),map_location='cpu',weights_only=True)
        net.load_state_dict(obj.get('model',obj));net.requires_grad_(False)
        records=[];mechanisms=[];errors=[]; coords=[]; ys=[]
        for n,d,x,target,gold in panels(net,dev):
            coords.append((n,d));ys.append(gold)
            caches={k:prefix(net,x,k) for k in (0,1)}
            if stage!='truth':
                fields=[];qc=[]
                for pref,sp in ((0,0),(1,0),(0,1),(1,1)):
                    rr=Reader(net,x,caches[pref],sp,(w,p))
                    vec,err=e1(rr,x,target,net,caches[pref],w,p,pref,sp)
                    fields.append(vec);qc.append(err)
                mechanisms.append(fields);errors.append(qc)
            rr=Reader(net,x,caches[1],1,(w,p));z0,base=rr.trajectory()
            strengths=(.25,.5,1.) if dev else (.35,.75)
            for alpha in strengths:
                if stage=='truth':
                    joint=rr.trajectory(patch=target,scale=alpha)[0]
                    records.append(joint.cpu().numpy());continue
                terms,_=rr.factors(base,patch=target,scale=alpha)
                def mapping(u):return rr.trajectory(inject=u)[0]
                def push(u):
                    _,j=torch.func.jvp(mapping,(torch.zeros_like(u),),(u,))
                    return j
                all_terms=push(terms.sum(1));without_product=push(terms[:,:2].sum(1))
                k=rr.trajectory(patch=target,scale=alpha,parts='K')[0]
                v=rr.trajectory(patch=target,scale=alpha,parts='V')[0]
                row=[z0,k+v-z0,z0+all_terms,z0+without_product]
                if dev:row.append(rr.trajectory(patch=target,scale=alpha)[0])
                records.append(torch.stack(row).cpu().numpy())
        np.savez_compressed(nfile,z=np.asarray(records),coords=coords,gold=ys,terms=mechanisms,errors=errors,
                            seed=spec['seed'],uid=uid)
        print(stage,uid,flush=True)
def fit():
    def centered(x):return x-x.mean(-1,keepdims=True)
    numer=den=0.
    for f in sorted((HERE/'dev').glob('*.npz')):
        z=np.load(f)['z'];dx=centered(z[:,2]-z[:,0]);dy=centered(z[:,4]-z[:,0])
        numer+=np.sum(dx*dy);den+=np.sum(dx*dx)
    b=numer/den
    assert len(list((HERE/'dev').glob('*.npz')))==8
    out=HERE/'predictions';out.mkdir(exist_ok=True);hashes={}
    for f in sorted((HERE/'forecast').glob('*.npz')):
        z=np.load(f)['z'];pred=np.concatenate((z,(z[:,0]+b*(z[:,2]-z[:,0]))[:,None]),axis=1)
        dest=out/f.name;np.savez_compressed(dest,z=pred);hashes[f.name]=hashlib.sha256(dest.read_bytes()).hexdigest()
    assert len(hashes)==10
    (out/'seal.json').write_text(json.dumps(dict(coefficient=float(b),files=hashes),indent=2))
if __name__=='__main__':
    import sys
    if sys.argv[1]=='fit':fit()
    else:run(sys.argv[1])
