"""Private generator. Only post-update diagnostic readouts leave the support interface."""
import secrets
import sys
import numpy as np
import torch
from protocol import DATA, ARMS, ROOT, ETA, save, load, sha, source_set, design, uniforms, inputs
from policy import Policy

KEY=DATA/'private'/'key.json'

def seal():
    if (DATA/'commit.json').exists() or KEY.exists():
        raise RuntimeError('run already sealed')
    rng=np.random.default_rng(secrets.randbits(128))
    center=np.array([0.,.9,.25,.7,.3,.2,.2])
    # This family and the polynomial observer have different functional forms.
    key=dict(c=(center+rng.uniform(-.16,.16,len(center))).tolist(),
             momentum=float(rng.uniform(.47,.76)), salt=secrets.token_hex(24))
    save(KEY,key)
    KEY.chmod(0o600)
    save(DATA/'commit.json',dict(key_sha256=sha(KEY),sources={p.name:sha(p) for p in source_set()}))

def credit(z,key):
    r,u=np.array(z).T
    c=key['c']
    return c[0]+c[1]*r+c[2]*u+c[3]*r*u+c[4]*np.sin(1.7*r)+c[5]*np.cos(1.5*u)+c[6]*np.tanh(1.6*(r-u))

def support(arm):
    key=load(KEY)
    assert sha(KEY)==load(DATA/'commit.json')['key_sha256']
    p=Policy(arm)
    origin=p.read('support')
    outputs={}
    for phase,count,steps in [('single',24,1),('pair',8,2)]:
        out=[]
        for ep in range(count):
            w=p.base
            v=torch.zeros_like(w)
            seq=[]
            for t in range(steps):
                p.set(w)
                rows=design(ep,t,phase)
                acts,probs=p.sample(rows,uniforms(ep,t,phase))
                z=inputs(rows,acts)
                g=p.gradient(rows,acts,credit(z,key))
                v=key['momentum']*v+ETA*(1-key['momentum'])*g
                w=w+v
                p.set(w)
                seq.append(dict(actions=acts,probabilities=probs,response=(p.read('support')-origin).tolist()))
            out.append(seq)
        outputs[phase]=out
        print(arm,phase,'complete',flush=True)
    save(DATA/'public'/f'{arm}.json',dict(start=p.start_hash,baseline=origin.tolist(),**outputs))

if __name__=='__main__':
    if sys.argv[1]=='seal':
        seal()
    else:
        assert sys.argv[1] in ARMS
        support(sys.argv[1])
