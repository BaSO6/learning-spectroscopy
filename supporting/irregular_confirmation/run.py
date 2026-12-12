"""Independent training and probability measurements; ground truth is used by model builder only."""
import csv
import json
import os
from pathlib import Path
import time
import sys

import numpy as np
import torch
from torch.nn import functional as F
from fixtures import fixture

# Previous local baseline or the corresponding remote experiment folder.
here=Path(__file__).resolve().parent
previous=Path(os.environ.get('POSITION_REFERENCE',here.parent/'position_confirmation'))
sys.path.insert(0,str(previous))
from run import new_model
from reference.cases import training
from reference.measure import eval_cell


def train(spec):
    model=new_model(spec)
    rng=np.random.default_rng(spec['seed']+11500)
    opt=torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.005,fused=True)
    hist=[]
    for i in range(640):
        x,y=(torch.as_tensor(v,device='cuda') for v in training(rng,80))
        opt.param_groups[0]['lr']=.0015*min(1.,(i+1)/20)*(.25+.75*(1+np.cos(np.pi*i/640))*.5)
        opt.zero_grad(set_to_none=True)
        pred=model(x)
        loss=F.cross_entropy(pred,y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        if (i+1)%80==0:
            hist.append([i+1,float(loss.detach()),float((pred.argmax(-1)==y).float().mean())])
    return model,hist


def main():
    manifest=json.loads((here/'sealed_manifest.json').read_text())
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('high')
    (here/'checkpoints').mkdir(exist_ok=True)
    # CPU arrays avoid reserving GPU memory across hundreds of long contexts.
    data={}
    for split,ns,ds,gs in [
            ('fit',range(38,63),(3,5,8,10,13,16,19,23,27),(1,)),
            ('test',range(69,94),(2,4,7,9,12,15,18,22,26),(1,2))]:
        for n in ns:
            for d in ds:
                for gap in gs:
                    data[(split,n,d,gap)]=fixture(n,d,gap)
    for stage in ('dev','held'):
        directory=here/('dev_records' if stage=='dev' else 'records')
        directory.mkdir(exist_ok=True)
        for spec in manifest[stage]:
            start=time.monotonic()
            rid=spec['endpoint']
            torch.manual_seed(spec['seed'])
            if stage=='held':
                model,hist=train(spec)
                torch.save(dict(model=model.state_dict(),history=hist),here/'checkpoints'/f'{rid}.pt')
            else:
                model=new_model(spec)
                model.load_state_dict(torch.load(previous/'checkpoints'/f'{rid}.pt',weights_only=True))
            model.eval()
            with (directory/f'{rid}.csv').open('w') as f:
                w=csv.writer(f)
                w.writerow(['split','n','d','gap','ii','ij','ji','jj','p_correct'])
                for (split,n,d,gap),(xx,yy) in data.items():
                    entry=(torch.as_tensor(xx,device='cuda'),torch.as_tensor(yy,device='cuda'))
                    w.writerow([split,n,d,gap]+eval_cell(model,entry))
            print(stage,rid,round(time.monotonic()-start,1),flush=True)


if __name__=='__main__':
    main()
