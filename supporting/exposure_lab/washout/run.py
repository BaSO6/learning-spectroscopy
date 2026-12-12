"""Continued generic-only supervision. No private token is present in the washout tape."""
from pathlib import Path
import sys
import json
import hashlib
import os

import numpy as np
import torch
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from dosage import SEEDS, Loop, summarize, score, assignments
from experiment import DOM, ops, state_train, predict


def public_eval(net, state_q):
    ids=np.repeat(np.arange(8,12),8)
    opx,opy=ops(ids,-1,np.tile(np.arange(8),4))
    res={}
    for key,(x,y) in [('ops',(opx,opy)),('state',state_q)]:
        p=predict(net,x)
        res[key]=dict(correct=int((p.argmax(-1)==y).sum()),n=len(y),
                      mean_p=float(p[np.arange(len(y)),y].mean()))
    return res


def generic_tape(seed):
    batches=[];hashed=hashlib.sha256()
    for step in range(240):
        rng=np.random.default_rng([seed,2839331,step])
        n=(53,53,54)[step%3]
        s,sy=state_train(rng,n)
        j=80-n
        p,py=ops(rng.integers(8,12,size=j),-1,rng.integers(8,size=j))
        x=np.concatenate((s,p));y=np.concatenate((sy,py))
        assert not np.any((x>=DOM)&(x<DOM+8))
        hashed.update(x.tobytes());hashed.update(y.tobytes())
        batches.append((torch.as_tensor(x,device='cuda'),torch.as_tensor(y,device='cuda')))
    return batches,hashed.hexdigest()


def main():
    torch.set_num_threads(1);torch.set_float32_matmul_precision('high')
    out=HERE/'endpoints'
    out.mkdir(exist_ok=True)
    tape_meta={}
    state_q=state_train(np.random.default_rng(4792881),768)
    for seed in SEEDS:
        tape,h=generic_tape(seed)
        tape_meta[seed]=h
        dose,late=assignments(seed)
        for timing in ('uniform','concentrated'):
            parent=HERE.parent/'endpoints'/f'{seed}-{timing}-0.0015'
            net=Loop().cuda()
            net.load_state_dict(torch.load(Path(str(parent)+'.pt'),map_location='cpu',weights_only=True))
            start_data=json.loads(Path(str(parent)+'.json').read_text())
            opt=torch.optim.AdamW(net.parameters(),lr=.00075,weight_decay=.02,fused=True)
            checkpoints=[]
            for step in range(241):
                if step in (0,60,240):
                    net.eval()
                    probes=summarize(net)
                    scores=score(probes,dose,late)
                    if step==0:
                        assert scores['assigned']==start_data['assigned']
                        assert scores['within_dose_timing']==start_data['within_dose_timing']
                        for new,old in zip(probes,start_data['probes']):
                            assert new['accuracy']==old['accuracy']
                            assert np.allclose(new['interval'],old['interval'],atol=2.e-6,rtol=0)
                    checkpoints.append(dict(step=step,scores=scores,probes=probes,
                                            public=public_eval(net,state_q)))
                if step==240:
                    break
                x,y=tape[step]
                net.train()
                opt.zero_grad(set_to_none=True)
                loss=F.cross_entropy(net(x),y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
                opt.step()
            name=f'{seed}-{timing}'
            torch.save(net.state_dict(),out/(name+'.pt'))
            result=dict(seed=seed,timing=timing,lr=.00075,source_lr=.0015,tape_sha256=h,
                        dose=dose.tolist(),late=late.tolist(),snapshots=checkpoints)
            (out/(name+'.json')).write_text(json.dumps(result))
            print(name,[s['scores']['exact'] for s in checkpoints],flush=True)
    (HERE/'environment.json').write_text(json.dumps(dict(torch=torch.__version__,gpu=torch.cuda.get_device_name(0),
         cuda_visible=os.getenv('CUDA_VISIBLE_DEVICES'),tape_sha256=tape_meta,
         script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=2))


if __name__=='__main__':
    main()
