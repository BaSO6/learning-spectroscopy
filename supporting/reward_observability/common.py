import json,hashlib,time
from pathlib import Path
import numpy as np
import torch
from tasks import states,CAND
DEV=[311,337,359]; TEST=[1409,1423,1451,1481,1499]
TAU=.35
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def mark(path,**kw):
    with open(path,'a') as f:f.write(json.dumps(dict(time_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**kw))+'\n')
def as_tensor(a):return torch.as_tensor(np.asarray(a),device='cuda')
def labels(rows):
    ends=np.array([states(q)[2] for q in rows]); mids=np.stack([states(q)[1] for q in rows])
    return as_tensor(np.equal(CAND[:,2],ends[:,None])).float(),as_tensor(np.equal(CAND[:,1],mids[:,CAND[:,0]])).float()
def objective(s,base,reward):
    lp=s.log_softmax(-1);p=lp.exp()
    er=(p*reward).sum(-1).mean()
    return TAU*(p*(lp-base.log_softmax(-1))).sum(-1).mean()-er,er
def sequence(l):
    ax=l[:,:,0,:2];m=l[:,:,1:3,2:];f=l[:,:,3:,2:]
    return (ax[:,:,:,None,None]+m[:,:,:,:,None]+f.reshape(*ax.shape,4,4)).flatten(2)
def pack(s,ids,top,topv,rows,**extra):
    """Top-1 free autoregressive response, separate from normalized finite candidate policy."""
    t=top[...,0];a0=t[:,:,0];axis=(a0==ids[1]).long(); ai=(a0==ids[0])|(a0==ids[1])
    m0=t.gather(2,(axis+1).unsqueeze(-1)).squeeze(-1)
    vocab=torch.tensor(ids[2:],device=t.device);mm=m0[:,:,None]==vocab
    mi=mm.long().argmax(-1); f0=t.gather(2,(3+4*axis+mi).unsqueeze(-1)).squeeze(-1)
    legal=ai & mm.any(-1) & (f0[:,:,None]==vocab).any(-1)
    _,_,f=zip(*(states(q) for q in rows));m=as_tensor(np.stack([states(q)[1] for q in rows]))
    answer=f0==vocab[as_tensor(f)[:,None]]
    chosen_mid=m.gather(1,axis)
    return dict(logp=s,top_ids=top.to(torch.int32),top_logp=topv,legal=legal,answer_correct=legal & answer,
                process_correct=legal & (mi==chosen_mid),valid_mass=s.logsumexp(-1).exp(),**extra)
def export(path,d):np.savez_compressed(path,**{k:v.detach().cpu().numpy() for k,v in d.items()})
