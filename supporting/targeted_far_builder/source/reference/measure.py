"""Causal input value replacements, keeping token identity and positions matched."""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch

TRAIN_N,TEST_N=range(38,46),range(47,52)
TRAIN_D,TEST_D=(1,3,5,7,9,11,15,19),(2,4,6,8,10,13,17,21,25)
MODES=('full','local_block','topk','latent_topk')


def fixture(n,d):
    b=48
    rng=np.random.default_rng(2011651+71*n+d)
    i,j=n-d-2,n-d-1
    x=np.zeros((b,n+2,4),dtype=np.int64)
    keys=rng.random((b,32)).argsort(axis=1)[:,:7]
    vals=rng.integers(16,size=(b,n))
    oldbase=rng.random((b,16)).argsort(axis=1)[:,:4]
    draws=rng.integers(2,7,size=(b,n))
    other=keys[np.arange(b)[:,None],draws]
    for row in range(b):
        e0,e1=rng.choice(i,2,replace=False)
        other[row,[e0,i]]=keys[row,0]
        other[row,[e1,j]]=keys[row,1]
        vals[row,[e0,e1]]=oldbase[row,:2]
    vals[:,i]=vals[:,j]=oldbase[:,2]
    x[:,:n,0],x[:,:n,1]=other//8,other%8
    x[:,:n,2]=vals
    x[:,n]=[4,8,16,1]
    x[:,n+1,2:]=[16,3]
    batch=[]
    for q in range(2):
        for edit in (None,i,j):
            z=x.copy()
            z[:,-1,0],z[:,-1,1]=keys[:,q]//8,keys[:,q]%8
            if edit is not None:
                z[:,edit,2]=oldbase[:,3]
            batch.append(z)
    return np.concatenate(batch,axis=0),oldbase[:,2]


@torch.inference_mode()
def eval_cell(model,prepared):
    x,labels=prepared
    p=model(x).float().softmax(-1).reshape(2,3,-1,16)
    tv=(p[:,1:]-p[:,:1]).abs().sum(-1)*.5
    rows=torch.arange(len(labels), device=x.device)
    correct=p[:,0,rows,labels].mean()
    return tv.mean(-1).reshape(-1).tolist()+[float(correct)]


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("repo",type=Path)
    ap.add_argument("out",type=Path)
    args=ap.parse_args()
    sys.path.insert(0,str(args.repo))
    from model import MemoryModel
    args.out.mkdir(parents=True,exist_ok=True)
    torch.set_float32_matmul_precision("high")
    data={}
    for sp,ns,ds in (("fit",TRAIN_N,TRAIN_D),("test",TEST_N,TEST_D)):
        for n in ns:
            for d in ds:
                x,y=fixture(n,d)
                data[sp,n,d]=(torch.tensor(x,device='cuda'),torch.tensor(y,device='cuda'))
    for seed in (1101,1102,2201,2202):
        for mech in MODES:
            m=MemoryModel(mech).cuda().eval()
            ck=torch.load(args.repo/"results"/"runs"/f"s{seed}_{mech}.pt",weights_only=False)
            m.load_state_dict(ck['model'])
            for mode in ((mech,'local_block' if mech=="full" else "full") if mech in ("full","local_block") else (mech,)):
                m.mode=mode
                m.core.mode=mode
                fname=args.out/f"{seed}-{mech}-{mode}.csv"
                with fname.open('w') as f:
                    w=csv.writer(f);w.writerow(["split","n","d","ii","ij","ji","jj","p_correct"])
                    for (sp,n,d),entry in data.items():
                        w.writerow([sp,n,d]+eval_cell(m,entry))
                print(fname.name,flush=True)


if __name__=="__main__": main()
