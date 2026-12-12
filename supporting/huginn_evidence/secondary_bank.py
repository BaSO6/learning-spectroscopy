"""Independent queries on saved Huginn endpoints; protocol fixed after 4.5 seed pairs."""
from pathlib import Path
import json, time
import torch
from safetensors.torch import load_file
from peft.utils import set_peft_model_state_dict
from transformers import AutoTokenizer
from huginn_confirmation import OUT, PLAN, HUGINN_DIR, make_model, make_items, tensor, reset_rng, dump, build_huginn_gen_dom, SimpleHuginnCache, aggregate_huginn_cache
from summarize_huginn import contrast
SEED=624123
TERMS=[(.5,'a','a'),(-.5,'b','a'),(.5,'b','b'),(-.5,'a','b')]

@torch.no_grad()
def observe(raw,items):
    rows=[]
    for i,item in enumerate(items):
        pi=tensor([item['pids']]);n=pi.shape[1]
        reset_rng(SEED+32+391*i)
        prefix=SimpleHuginnCache()
        raw(input_ids=pi,position_ids=torch.arange(n,device='cuda')[None,:],past_key_values=prefix,use_cache=True,num_steps=(0,8))
        row={'index':i,'ids':item['ids'],'q':{}}
        for key in ('a','b'):
            qi=tensor([item['queries'][key]]);reset_rng(SEED+32+391*i+1)
            cache=aggregate_huginn_cache(prefix,raw.config.n_layers_in_prelude,raw.config.n_layers_in_recurrent_block,8,'full')
            logits=raw(input_ids=qi,position_ids=torch.arange(n,n+qi.shape[1],device='cuda')[None,:],past_key_values=cache,use_cache=True,num_steps=(0,8)).logits[0,-1]
            p=logits.float().softmax(-1);vals,idx=p.topk(20);vals,idx=vals.tolist(),idx.tolist()
            row['q'][key]={'top20_ids':idx,'top20_p':vals,'missing_ub':max(0.,min(vals[-1],1-sum(vals)))}
        rows.append(row)
    return rows

def main():
    out=OUT/'independent_bank';out.mkdir(exist_ok=True)
    threshold=json.loads((OUT/'secondary_threshold.json').read_text())['strict_top20_C_threshold']
    dump(out/'protocol.json',{'seed':SEED,'n':64,'distance':32,'metric':'same off-target C','threshold':threshold,
                 'seeds':PLAN['seeds'],'K':[2,8],'rule':'secondary query-panel replication, fixed after first four training pairs and fifth K2 endpoint; all runs use step120'})
    tok=AutoTokenizer.from_pretrained(HUGINN_DIR,trust_remote_code=True)
    dom=build_huginn_gen_dom(tok);items=make_items(tok,dom,32,SEED,64)
    old=json.loads((OUT/'fixtures.json').read_text())['test']['32']
    assert not {r['prefix'] for r in old}.intersection(r['prefix'] for r in items)
    dump(out/'fixtures.json',items)
    model=make_model(711);model.eval();summary={}
    for seed in PLAN['seeds']:
        for k in PLAN['K']:
            name=f's{seed}_full_k{k}';branch=OUT/name
            while not (branch/'summary.json').exists():
                time.sleep(5)
            set_peft_model_state_dict(model,load_file(str(branch/'step120.safetensors')))
            rows=observe(model.base_model.model,items);lo,hi=contrast(rows,TERMS)
            dump(out/f'{name}.json',rows)
            summary[name]={'C_lo':lo,'C_hi':hi,'prediction':'K2' if lo>threshold else ('K8' if hi<threshold else 'abstain')}
            dump(out/'summary.json',summary)
            print('SECOND_BANK',name,lo,hi,summary[name]['prediction'],flush=True)
    print('SECOND_BANK_COMPLETE',flush=True)
if __name__=='__main__':main()
