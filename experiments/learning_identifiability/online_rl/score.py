import sys
import numpy as np
import torch
from protocol import DATA, METHODS, features, load, save, sha
from policy import Policy
from trajectory import trajectory, scratch, array_hash
from trainer import KEY, credit

def block_sums(truth,pred,sizes):
    """Per-module squared truth norm, predicted norm and squared error, in float64."""
    out=[]
    for a,b in zip(truth.split(sizes),pred.split(sizes)):
        x,y=a.double(),b.double()
        out.append(torch.stack([x.dot(x),y.dot(y),(x-y).square().sum()]))
    return torch.stack(out).cpu().tolist()

def score(arm,ep):
    receipt=load(DATA/'predictions'/arm/f'{ep}_receipt.json')
    assert sha(KEY)==load(DATA/'commit.json')['key_sha256']
    key=load(KEY)
    frozen=DATA/'frozen'/f'{arm}.json'
    assert load(DATA/'laws_frozen.json')[arm]==sha(frozen)
    law=load(frozen)
    records={}
    folder=scratch(arm,ep)
    p=Policy(arm)
    assert p.start_hash==law['start']
    for name in METHODS:
        path=DATA/'predictions'/arm/f'{ep}_{name}.json'
        assert sha(path)==receipt[name]
        records[name]=load(path)
        assert records[name]['start']==p.start_hash
    def effective(z):
        return (1-key['momentum'])*credit(z,key)
    def capture_alt(t,arr,record):
        np.save(folder/f'true_independent_{t}.npy',arr)
    alt=trajectory(p,arm,ep,'true_independent',key['momentum'],effective,True,capture_alt)
    records['true_independent']=alt
    parts=[]
    previous=torch.zeros_like(p.base)
    previous_pred={k:torch.zeros_like(p.base) for k in records}
    zeros=torch.zeros_like(p.base)
    def compare(t,arr,rec):
        nonlocal previous
        true=torch.from_numpy(arr).cuda()
        step=true-previous
        vals={}
        for k,record in records.items():
            predarr=np.load(folder/f'{k}_{t}.npy',mmap_mode='r')
            assert array_hash(predarr)==record['steps'][t]['state_sha']
            pred=torch.from_numpy(np.array(predarr)).cuda()
            vals[k]=dict(displacement=block_sums(true,pred,p.sizes),
                         increment=block_sums(step,pred-previous_pred[k],p.sizes))
            previous_pred[k]=pred
        vals['zero']=dict(displacement=block_sums(true,zeros,p.sizes),increment=block_sums(step,zeros,p.sizes))
        vals['independent_matched']=dict(displacement=block_sums(previous_pred['true_independent'],previous_pred['independent'],p.sizes))
        if t==15:
            checkpoints=DATA/'endpoints'/arm
            checkpoints.mkdir(parents=True,exist_ok=True)
            np.save(checkpoints/f'{ep}_truth.npy',arr)
            np.save(checkpoints/f'{ep}_recovered.npy',previous_pred['recovered'].cpu().numpy())
        previous=true
        parts.append(vals)
    truth=trajectory(p,arm,ep,'true',key['momentum'],effective,False,compare)
    for k in records:
        assert records[k]['output_start']==truth['output_start']
    grid=np.stack(np.meshgrid(np.linspace(-1,1,21),np.linspace(-1,1,21)),axis=-1).reshape(-1,2)
    truth_grid=credit(grid,key)
    hat_grid=features(grid)@law['fit']/(1-law['momentum'])
    save(DATA/'scores'/arm/f'{ep}.json',dict(arm=arm,episode=ep,active=sum(p.sizes),modules=p.names,
         sizes=p.sizes,blocks=parts,true_trace=truth,independent_truth=alt,key_sha=sha(KEY),
         credit_grid=dict(x=grid.tolist(),true=truth_grid.tolist(),pred=hat_grid.tolist())))
    # Only remove the ephemeral state files generated for this arm and episode.
    for name in records:
        for t in range(16):
            (folder/f'{name}_{t}.npy').unlink()
    print(arm,ep,'scored',flush=True)

if __name__=='__main__':
    score(sys.argv[1],int(sys.argv[2]))
