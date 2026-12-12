"""Recompute the frozen alternate-wording margins by a direct unpadded full-sequence read."""
import sys,json
import numpy as np
import torch
import experiment as e
from design import HERE,SEEDS,form,prompt,answer,logsums

@torch.inference_mode()
def main(shard):
    data,tok=e.init_data();qs=[q for q in data['held'] if q['family']==1]
    groups={}
    for i,q in enumerate(qs):
        for sw in (0,1):
            pi=e.enc(tok,prompt(q,sw))
            for t in (0,1):
                for v in (0,1):
                    tail=e.ids_for(tok,form(t,v,answer(q)))
                    groups.setdefault(len(pi),[]).append((i,sw,t*2+v,pi+tail[:-1],tail))
    base=e.base_model().eval();model=None
    out=HERE/'dense';out.mkdir(exist_ok=True)
    names=['base']+[f'{seed}_{a}' for seed in SEEDS for a in ('A','B','B0')]
    for name in names[shard::2]:
        if name=='base':raw=base
        else:
            path=HERE/'adapters'/name
            if model is None:model=e.PeftModel.from_pretrained(base,path,adapter_name=name)
            else:model.load_adapter(str(path),adapter_name=name)
            model.set_adapter(name);model.eval();raw=model.base_model.model
        event=np.zeros((len(qs),2,4))
        for n,rows in groups.items():
            for j in range(0,len(rows),16):
                batch=rows[j:j+16]; ids=torch.tensor([i[3] for i in batch],device='cuda')
                y=torch.tensor([i[4] for i in batch],device='cuda')
                _,hs,_=raw.model(input_ids=ids,use_cache=False)
                lp=raw.lm_head(hs[-1][:,n-1:]).float().log_softmax(-1).gather(-1,y[:,:,None]).sum(1)[:,0].cpu().numpy()
                for row,v in zip(batch,lp):event[row[:3]]=v
        scores=np.stack([[logsums(arr,q) for arr in sides] for sides,q in zip(event,qs)])
        np.savez_compressed(out/(name+'.npz'),event=event,scores=scores)
        print(name,flush=True)
if __name__=='__main__':main(int(sys.argv[1]))
