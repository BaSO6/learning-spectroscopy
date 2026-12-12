"""Target-write perturbations and query-time spatial/round cache pooling on public Ouro."""
import json
from pathlib import Path
import random

import numpy as np
import torch
from evaluate import BASE, CKPTS, build_specs, SimpleUTCache
from peft import PeftModel
from transformers import AutoTokenizer, AutoModelForCausalLM

HERE = Path(__file__).resolve().parent
OUT = HERE / 'ouro'
MODES = [(0,0),(0,1),(1,0),(1,1)]

def fixtures(tok):
    rng = random.Random(15713829)
    dom, _ = build_specs(tok)
    values, ids = dom['values'], dom['value_token_ids']
    rows = []
    for d in (4,16):
        for trial in range(6):
            target, other, distractor = rng.sample(['r1','r2','r3'],3)
            old, middle, new, changed = rng.sample(values,4)
            pre = ['[GEN]', f'INIT {target}={old} {other}={middle} {distractor}={old}',
                   f'SET {target}={middle}',f'SET {other}={old}']
            tail = [f'SET {rng.choice([other,distractor])}={rng.choice(values)}' for _ in range(d)]
            q = f'\nQuery NEW({target}). Answer:'
            qids = tok.encode(q,add_special_tokens=False)
            matched = [v for v in values if v not in (old,middle,new) and
                       len(tok.encode(f'SET {target}={v}\n',add_special_tokens=False)) ==
                       len(tok.encode(f'SET {target}={new}\n',add_special_tokens=False))]
            changed = rng.choice(matched)
            prefixes = []
            for v in (new,changed):
                assert tok.encode(q+' '+v,add_special_tokens=False)==qids+[ids[v]]
                seq = '\n'.join(pre+[f'SET {target}={v}']+tail)
                prefixes.append(tok.encode(seq,add_special_tokens=False))
            rows.append(dict(d=d,trial=trial,prefix=prefixes,q=qids,answers=[ids[new],ids[changed]]))
    return rows

def read_cache(cache, space, rounds):
    result = SimpleUTCache(96)
    for field in ('key_cache','value_cache'):
        src = getattr(cache,field)
        dst = [None]*96
        for layer in range(24):
            group = [src[r*24+layer] for r in range(4)]
            if rounds:
                group = [torch.stack(group).mean(0)]*4
            for r,t in enumerate(group):
                if space:
                    n = 3*((t.size(2)-8)//3)
                    t = torch.cat([t[:,:,:n].unflatten(2,(n//3,3)).mean(3),t[:,:,n:]],2)
                dst[r*24+layer] = t
        setattr(result,field,dst)
    return result

@torch.inference_mode()
def main():
    OUT.mkdir(exist_ok=True)
    tok=AutoTokenizer.from_pretrained(BASE,trust_remote_code=True)
    items=fixtures(tok)
    (OUT/'fixtures.json').write_text(json.dumps(items))
    base=AutoModelForCausalLM.from_pretrained(BASE,trust_remote_code=True,torch_dtype=torch.bfloat16,device_map='cuda').eval()
    model=None
    for seed in (303,404,505):
        for recipe in ('full','mean_kv'):
            name=f'plain_matched__{recipe}__s{seed}'
            if model is None: model=PeftModel.from_pretrained(base,str(CKPTS/name),adapter_name=name)
            else: model.load_adapter(str(CKPTS/name),adapter_name=name)
            model.set_adapter(name);model.eval();raw=model.base_model.model
            logits=[]; qa=[]
            for i,row in enumerate(items):
                assert len(row['prefix'][0])==len(row['prefix'][1])
                ids=torch.tensor(row['prefix'],device='cuda')
                q=torch.tensor([row['q']]*2,device='cuda')
                cache=SimpleUTCache(96)
                raw.model(input_ids=ids,past_key_values=cache,use_cache=True)
                block=[]
                for s,r in MODES:
                    c=read_cache(cache,s,r)
                    pos=torch.arange(q.size(1),device='cuda')
                    _,hs,_=raw.model(input_ids=q,past_key_values=c,use_cache=True,
                                     position_ids=(pos+ids.size(1))[None,:].expand(2,-1),
                                     cache_position=pos+c.get_seq_length())
                    z=raw.lm_head(hs[-1][:,-1]).float()
                    block.append(z.cpu().half().numpy())
                    if i==0 and (s,r)==(0,0):
                        _,ref,_=raw.model(input_ids=torch.cat([ids,q],1),use_cache=False)
                        ref=raw.lm_head(ref[-1][:,-1]).float()
                        qa.append(float((z.softmax(-1)-ref.softmax(-1)).abs().sum(-1).max()/2))
                logits.append(block)
            np.savez_compressed(OUT/(name+'.npz'),logits=np.array(logits),qa=qa)
            print(name,qa,flush=True)
if __name__=='__main__':main()
