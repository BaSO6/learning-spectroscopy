"""New paired seeds at two budgets. First 640 steps match run.py's schedule exactly."""
import csv
import gzip
import json
import os
import shutil
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from cases import training
from model import MemoryModel
from run import BATCH, STEPS, MECHANISMS, HEADER, build_eval, evaluate

SEEDS=[3301,3302]
HORIZONS=(640,1280)
BASE=Path('budget_shift')

def save_eval(m,seed,mech,h,history,ev):
    out=BASE/f'step{h}'/'runs'; out.mkdir(parents=True,exist_ok=True)
    rid=f's{seed}_{mech}'
    summary,ref=evaluate(m,rid,ev,out)
    parent=dict(seed=seed,seed_split='budget_validation',mechanism=mech,train_steps=h,train_examples=h*BATCH,run_id=rid,training_parent=rid,parameter_count=sum(p.numel() for p in m.parameters()),history=list(history))
    torch.save({'seed':seed,'mechanism':mech,'step':h,'model':m.state_dict()},out/f'{rid}.pt')
    (out/f'{rid}.json').write_text(json.dumps(dict(parent,**summary),indent=2))
    if mech=='full':
        cid=rid+'_clone'; s,_=evaluate(m.frozen_copy(),cid,ev,out,ref); assert s['clone_max_abs']==0
        (out/f'{cid}.json').write_text(json.dumps(dict(parent,**s,run_id=cid,mechanism='full_clone'),indent=2))


def main():
    torch.set_num_threads(1); torch.set_float32_matmul_precision('high'); ev=build_eval()
    for seed in SEEDS:
        rng=np.random.default_rng(seed+11500)
        data=[tuple(torch.as_tensor(a,device='cuda') for a in training(rng,BATCH)) for _ in range(HORIZONS[-1])]
        for mech in MECHANISMS:
            rid=f's{seed}_{mech}'
            if (BASE/'step1280'/'runs'/f'{rid}.json').exists(): continue
            torch.manual_seed(seed); m=MemoryModel(mech).cuda(); opt=torch.optim.AdamW(m.parameters(),lr=.0015,weight_decay=.005,fused=True)
            history=[]; losses=[]; acc=[]
            for i,(x,y) in enumerate(data):
                m.train()
                lr=.0015*min(1.,(i+1)/20)*(.25+.75*(1+np.cos(np.pi*i/STEPS))*.5) if i<STEPS else .0015*.25
                opt.param_groups[0]['lr']=lr
                opt.zero_grad(set_to_none=True); z=m(x); loss=F.cross_entropy(z,y); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.0); opt.step()
                losses.append(loss.detach()); acc.append((z.detach().argmax(-1)==y).float().mean())
                if (i+1)%80==0:
                    history.append(dict(step=i+1,loss=float(torch.stack(losses).mean()),acc=float(torch.stack(acc).mean()))); losses=[]; acc=[]
                if i+1 in HORIZONS:
                    save_eval(m,seed,mech,i+1,history,ev); print('DONE',rid,i+1,history[-1],flush=True)
        del data
    for h in HORIZONS:
        root=BASE/f'step{h}'; runs=root/'runs'
        with gzip.open(root/'responses.csv.gz','wt',compresslevel=4,newline='') as dst:
            csv.writer(dst).writerow(HEADER)
            for part in sorted(runs.glob('*.csv.gz')):
                with gzip.open(part,'rt') as src: next(src); shutil.copyfileobj(src,dst)
        with (root/'models.csv').open('w',newline='') as dst:
            fields=['run_id','mechanism','seed','seed_split','parameter_count','training_parent']; w=csv.writer(dst); w.writerow(fields)
            for f in sorted(runs.glob('*.json')):
                a=json.loads(f.read_text()); w.writerow([a[k] for k in fields])
    print('COMPLETE',flush=True)

if __name__=='__main__': main()
