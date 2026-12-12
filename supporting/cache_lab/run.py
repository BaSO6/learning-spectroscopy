"""Run with CUDA_VISIBLE_DEVICES=0 python -u run.py. Resume completed runs."""
import argparse
import csv
import gzip
import json
import hashlib
import os
from pathlib import Path
import time
import numpy as np
import torch
import torch.nn.functional as F
from cases import training, eval_groups
from model import MemoryModel

MECHANISMS=['full','gqa','mqa','latent','topk','local_block','mean_round','latent_topk']
SEEDS=[1101,1102,2201,2202]
HEADER=['run_id','case_id','split','d','M','similar','phase','query','slot','correct','old','new','foil',*['p'+str(i) for i in range(16)]]
BATCH=80
STEPS=640

def build_eval():
    groups={}
    for n,x,y,meta in eval_groups():
        groups.setdefault(n,[]).append((x,meta))
    batches=[]
    for n,parts in groups.items():
        xs=np.concatenate([x for x,_ in parts]); met=[i for _,rows in parts for i in rows]
        for i in range(0,len(xs),192):
            batches.append((torch.as_tensor(xs[i:i+192],device='cuda'),met[i:i+192]))
    return batches


def evaluate(model,rid,ev,out,reference=None):
    model.eval(); total=0; correct=0; maxerr=0.; allpr=[]
    target=out/f'{rid}.csv.gz'
    with torch.inference_mode(), gzip.open(str(target)+'.part','wt',compresslevel=2,newline='') as f:
        wr=csv.writer(f); wr.writerow(HEADER)
        for i,(x,rows) in enumerate(ev):
            p=model(x).float().softmax(-1).cpu().numpy()
            if rid.endswith('_full'):
                allpr.append(p)
            if reference is not None:
                maxerr=max(maxerr,float(np.abs(p-reference[i]).max()))
            wr.writerows((rid,*row,*[format(float(v),'.8g') for v in pr]) for row,pr in zip(rows,p))
            correct+=sum(int(j==row[8]) for j,row in zip(p.argmax(1),rows)); total+=len(rows)
    os.replace(str(target)+'.part',target)
    return {'n_responses':total,'eval_acc':correct/total,'clone_max_abs':maxerr if reference is not None else None},allpr


def run():
    ap=argparse.ArgumentParser(); ap.add_argument('--output',default='results'); args=ap.parse_args()
    root=Path(args.output); root.mkdir(exist_ok=True); out=root/'runs'; out.mkdir(exist_ok=True)
    torch.set_num_threads(1); torch.set_float32_matmul_precision('high')
    print(torch.__version__,torch.cuda.get_device_name(0),flush=True)
    ev=build_eval()
    allruns=[]
    for seed in SEEDS:
        rng=np.random.default_rng(seed+11500)
        train=[tuple(torch.as_tensor(a,device='cuda') for a in training(rng,BATCH)) for _ in range(STEPS)]
        for mech in MECHANISMS:
            rid=f's{seed}_{mech}'; cloneid=f's{seed}_full_clone'
            if (out/f'{rid}.json').exists() and (mech!='full' or (out/f'{cloneid}.json').exists()):
                continue
            torch.manual_seed(seed)
            model=MemoryModel(mech).cuda(); opt=torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.005,fused=True)
            train_ckpt=out/f'{rid}.pt'
            if train_ckpt.exists():
                ckpt=torch.load(train_ckpt,weights_only=False); model.load_state_dict(ckpt['model']); hist=ckpt['history']
            else:
                hist=[]; losses=[]; acc=[]; t=time.time()
                for i,(x,y) in enumerate(train):
                    lr=.0015*min(1.,(i+1)/20)*(.25+.75*(1+np.cos(np.pi*i/STEPS))*.5)
                    opt.param_groups[0]['lr']=lr
                    opt.zero_grad(set_to_none=True); logits=model(x); loss=F.cross_entropy(logits,y)
                    loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step()
                    losses.append(loss.detach()); acc.append((logits.detach().argmax(-1)==y).float().mean())
                    if (i+1)%80==0:
                        rec={'step':i+1,'loss':float(torch.stack(losses).mean()),'acc':float(torch.stack(acc).mean())}
                        print(rid,rec,'elapsed',round(time.time()-t,1),flush=True); hist.append(rec); losses=[]; acc=[]
                torch.save({'model':model.state_dict(),'seed':seed,'mechanism':mech,'history':hist},str(train_ckpt)+'.part'); os.replace(str(train_ckpt)+'.part',train_ckpt)
            res,ref=evaluate(model,rid,ev,out)
            common={'run_id':rid,'seed':seed,'seed_split':'development' if seed in SEEDS[:2] else 'confirmation','mechanism':mech,'parameter_count':sum(p.numel() for p in model.parameters()),'train_steps':STEPS,'train_examples':STEPS*BATCH}
            for name,record in [(rid,dict(common,**res,history=hist))]:
                (out/f'{name}.json').write_text(json.dumps(record,indent=2)); print('DONE',name,res,flush=True)
            if mech=='full':
                clone=model.frozen_copy(); cr,_=evaluate(clone,cloneid,ev,out,ref)
                if cr['clone_max_abs']!=0:
                    raise RuntimeError(f'Frozen clone differs {cr}')
                (out/f'{cloneid}.json').write_text(json.dumps(dict(common,**cr,mechanism='full_clone',run_id=cloneid,history=hist),indent=2)); print('DONE',cloneid,cr,flush=True)
        del train
    with gzip.open(root/'responses.csv.gz','wt',compresslevel=4,newline='') as f:
        w=csv.writer(f); w.writerow(HEADER)
        for p in sorted(out.glob('*.csv.gz')):
            with gzip.open(p,'rt') as inp:
                next(inp)
                for line in inp: f.write(line)
    with (root/'models.csv').open('w',newline='') as f:
        w=csv.writer(f); w.writerow(['run_id','mechanism','seed','seed_split','parameter_count','training_parent'])
        for p in sorted(out.glob('*.json')):
            rec=json.loads(p.read_text()); w.writerow([rec[k] for k in ['run_id','mechanism','seed','seed_split','parameter_count']]+[f"s{rec['seed']}_full" if rec['mechanism']=='full_clone' else rec['run_id']])
    print('COMPLETE',flush=True)

if __name__=='__main__': run()
