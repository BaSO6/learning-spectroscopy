import hashlib
from pathlib import Path
import numpy as np
import torch
from protocol import ETA,DATA,design,uniforms,features,inputs,save

def scratch(arm,ep):
    return Path('/dev/shm/ouro_online_rl_20261211')/arm/str(ep)

def array_hash(a):
    return hashlib.sha256(memoryview(a).cast('B')).hexdigest()

def trajectory(p,arm,ep,name,lam,effective,alternate,consume):
    w=p.base
    v=torch.zeros_like(w)
    records=[]
    p.set(w)
    f0=p.read('test')
    for t in range(16):
        rows=design(ep,t,'test')
        acts,probs=p.sample(rows,uniforms(ep,t,'test',alternate))
        z=inputs(rows,acts)
        b=effective(z)
        old=w
        v=lam*v+ETA*p.gradient(rows,acts,b)
        w=w+v
        p.set(w)
        displacement=(w-p.base).cpu().numpy()
        record=dict(t=t+1,actions=acts,probabilities=probs,z=z.tolist(),effective_credit=b.tolist(),
                    response=(p.read('test')-f0).tolist(),state_sha=array_hash(displacement))
        consume(t,displacement,record)
        records.append(record)
    return dict(arm=arm,ep=ep,method=name,start=p.start_hash,output_start=f0.tolist(),steps=records)

def run_predictions(p,arm,ep,law):
    from protocol import METHODS
    folder=scratch(arm,ep)
    folder.mkdir(parents=True,exist_ok=True)
    paths={}
    for name in METHODS:
        coef=np.array(law['linear' if name=='linear' else 'fit'])
        lam=0. if name=='no_history' else law['momentum']
        def effective(z):
            return features(z)[:,:len(coef)]@coef
        def capture(t,arr,record):
            np.save(folder/f'{name}_{t}.npy',arr)
        records=trajectory(p,arm,ep,name,lam,effective,name=='independent',capture)
        path=DATA/'predictions'/arm/f'{ep}_{name}.json'
        save(path,records)
        from protocol import sha
        paths[name]=sha(path)
    save(DATA/'predictions'/arm/f'{ep}_receipt.json',paths)
