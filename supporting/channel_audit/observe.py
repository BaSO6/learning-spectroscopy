"""Read out paired distributions and one-token deterministic outputs on new fixtures."""
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
ORIGINAL=Path(os.environ.get('POSITION_CONFIRMATION',str(HERE.parent/'position_confirmation')))
sys.path.insert(0,str(ORIGINAL))
from run import new_model
from reference.measure import TRAIN_N,TRAIN_D,TEST_N,TEST_D
SEED=14892031

def fixture(n,d):
    # Same generative law and tensor ordering as original reference/measure.py.
    b=48; rng=np.random.default_rng(SEED+71*n+d); i,j=n-d-2,n-d-1
    x=np.zeros((b,n+2,4),dtype=np.int64); keys=rng.random((b,32)).argsort(axis=1)[:,:7]; vals=rng.integers(16,size=(b,n)); oldbase=rng.random((b,16)).argsort(axis=1)[:,:4];draws=rng.integers(2,7,size=(b,n));other=keys[np.arange(b)[:,None],draws]
    for row in range(b):
        e0,e1=rng.choice(i,2,replace=False);other[row,[e0,i]]=keys[row,0];other[row,[e1,j]]=keys[row,1];vals[row,[e0,e1]]=oldbase[row,:2]
    vals[:,i]=vals[:,j]=oldbase[:,2];x[:,:n,0],x[:,:n,1]=other//8,other%8;x[:,:n,2]=vals;x[:,n]=[4,8,16,1];x[:,n+1,2:]=[16,3];batch=[]
    for q in range(2):
        for edit in (None,i,j):
            z=x.copy();z[:,-1,0],z[:,-1,1]=keys[:,q]//8,keys[:,q]%8
            if edit is not None:z[:,edit,2]=oldbase[:,3]
            batch.append(z)
    return np.concatenate(batch,axis=0),oldbase[:,2]

@torch.inference_mode()
def main():
    out=HERE/'records';out.mkdir(exist_ok=True); torch.set_num_threads(1);torch.set_float32_matmul_precision('high')
    cases={}; metadata=[]
    for sp,ns,ds in [('fit',TRAIN_N,TRAIN_D),('test',TEST_N,TEST_D)]:
        for n in ns:
            for d in ds:
                x,y=fixture(n,d);cases[sp,n,d]=(torch.tensor(x,device='cuda'),torch.tensor(y,device='cuda'));metadata.append(dict(split=sp,n=n,d=d,sha256_x=hashlib.sha256(x.astype('<i8').tobytes()).hexdigest()))
    (HERE/'fixture_hashes.json').write_text(json.dumps(metadata,indent=2))
    spec=json.loads((ORIGINAL/'sealed_manifest.json').read_text())['truth']
    for conf in spec:
        eid=conf['endpoint'];net=new_model(conf).eval();net.load_state_dict(torch.load(ORIGINAL/'checkpoints'/f'{eid}.pt',weights_only=True)); rows=[]
        # Export full per-query 16-way distributions (including deterministic token argmax).
        aa=[]
        for (sp,n,d),(x,y) in cases.items():
            prob=net(x).float().softmax(-1).reshape(2,3,48,16);idx=prob.argmax(-1);aa.append(prob.cpu().numpy()); assert (prob.sum(-1)-1).abs().max()<1e-5
            tv=.5*(prob[:,1:]-prob[:,:1]).abs().sum(-1); change=(idx[:,1:]!=idx[:,:1]).float()
            for limit in [4,12,48]:
                pp=prob[:,0,:limit].gather(-1,y[:limit][None,:,None].expand(2,-1,1)).mean().item(); acc=(idx[:,0,:limit]==y[:limit]).float().mean().item()
                for name,a,pc in [('probability',tv,pp),('greedy',change,acc)]:
                    rows.append((name,limit,sp,n,d,*a[:,:,:limit].mean(-1).reshape(-1).tolist(),pc))
        with (out/f'{eid}.csv').open('w',newline='') as f:
            w=csv.writer(f);w.writerow(['channel','budget','split','n','d','ii','ij','ji','jj','p_correct']);w.writerows(rows)
        np.savez_compressed(out/f'{eid}.npz',prob=np.stack(aa),greedy=np.stack(aa).argmax(-1).astype('uint8'))
        print('DONE',eid,flush=True)
if __name__=='__main__': main()
