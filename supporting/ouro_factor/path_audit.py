"""Separate cache transformation correctness, vocabulary head batching, and prefix batch precision."""
import json
from pathlib import Path
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM,AutoTokenizer
from ouro_kv_mechanisms import SimpleUTCache,aggregate_prefix_cache,forward_prefix_query_batched
from evaluate import BASE,CKPTS,OUT,QUESTIONS,tensors,transform,read,fixture

@torch.inference_mode()
def main():
    tok=AutoTokenizer.from_pretrained(BASE,trust_remote_code=True); items=fixture(tok); results=[]; model=None
    base=AutoModelForCausalLM.from_pretrained(BASE,trust_remote_code=True,torch_dtype=torch.bfloat16,device_map='cuda')
    for seed in [303,404,505]:
        for tr in ['full','mean_kv']:
            rid=f'plain_matched__{tr}__s{seed}'
            if model is None:model=PeftModel.from_pretrained(base,str(CKPTS/rid),adapter_name=rid)
            else:model.load_adapter(str(CKPTS/rid),adapter_name=rid)
            model.set_adapter(rid);model.eval();raw=model.base_model.model
            for d in (4,32):
                batch=[i for i in items if i['d']==d and not i['conflict']][:8];pi,pm,qi,qm,last,_=tensors(batch,tok.eos_token_id);p0,m0=pi[::4].contiguous(),pm[::4].contiguous(); pos=(m0.cumsum(-1)-1).clamp(min=0)
                layers=raw.config.num_hidden_layers; steps=raw.config.total_ut_steps; c=SimpleUTCache(layers*steps)
                pre,_,_=raw.model(input_ids=p0,attention_mask=m0,position_ids=pos,past_key_values=c,use_cache=True);c=pre.past_key_values
                for mode,leg in [('F','full'),('KV','mean_kv')]:
                    a=transform(raw,c,mode,m0); agg=aggregate_prefix_cache(c,layers,steps,leg)
                    # Exact compare before suffixes write into the fresh cache container.
                    for name in ('key_cache','value_cache'):
                        assert all(torch.equal(x[::4],y) for x,y in zip(getattr(a,name),getattr(agg,name)))
                    p=read(raw,a,pi,pm,qi,qm,last); del a
                    # Full legacy forward with identical 32 suffixes; unlike production, stage 1 is also repeated 32-fold.
                    p_legacy=forward_prefix_query_batched(raw,pi,pm,qi,qm,leg,3)[torch.arange(len(batch)*4,device='cuda'),last].float().softmax(-1)
                    ids=torch.tensor([[i['ids'][k] for k in ['old','new','foil']] for i in batch for q in QUESTIONS],device='cuda'); a=p.gather(1,ids);b=p_legacy.gather(1,ids); delta=a-b
                    rec=dict(run=rid,d=d,mode=mode,n_queries=len(last),cache_exact=True,label_mae=float(delta.abs().mean()),label_max=float(delta.abs().max()),group_new_delta=float(delta[:,1].mean()),top1_disagree=int((p.argmax(1)!=p_legacy.argmax(1)).sum()))
                    print(rec,flush=True);results.append(rec)
    (OUT/'path_audit.json').write_text(json.dumps(results,indent=2))
if __name__=='__main__':main()
