"""Compare intermediate readouts with actual early stopping and independent whole-sequence scores."""
import json
import numpy as np
import torch
import experiment as e
from design import HERE,form,answer,prompt
@torch.inference_mode()
def main():
    data,tok=e.init_data();rows=[]
    for label in ('base','619_A'):
        raw=e.base_model().eval()
        if label!='base':
            m=e.PeftModel.from_pretrained(raw,HERE/'adapters'/label).eval();raw=m.base_model.model
        with np.load(HERE/'observations'/(label+'.npz')) as f:record=f['fields']
        for idx in (0,65):
            q=data['held'][idx];pi=e.enc(tok,prompt(q,0))
            cand=[e.ids_for(tok,form(t,v,answer(q))) for t in (0,1) for v in (0,1)]
            ids=torch.tensor([pi+y[:-1] for y in cand],device='cuda')
            labels=torch.tensor(cand,device='cuda')[:,:,None]
            raw.model.total_ut_steps=4
            _,hs,_=raw.model(input_ids=ids,use_cache=False)
            for d in range(1,5):
                raw.model.total_ut_steps=d
                _,short,_=raw.model(input_ids=ids,use_cache=False)
                def probs(h):
                    z=raw.lm_head(h[:,len(pi)-1:]).float()
                    return z.log_softmax(-1).gather(-1,labels)[...,0]
                a,b=probs(hs[d-1]),probs(short[-1]);diff=(a-b).abs().max().item()
                orig=record[idx,0,d-1,...,0]; g=b.cpu().numpy()
                rows.append(dict(label=label,idx=idx,depth=d,stop_error=diff,scoring_logp_error=float(np.max(np.abs(orig-g))),
                                 event_probability_error=float(np.max(abs(np.exp(orig.sum(-1))-np.exp(g.sum(-1)))))))
                assert diff<=1e-5
            raw.model.total_ut_steps=4
    (HERE/'depth_audit.json').write_text(json.dumps(rows,indent=2))
if __name__=='__main__':main()
