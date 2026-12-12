"""Recheck the primary Ouro C through the original, unpadded singleton path."""
import json, os
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer
from peft import PeftModel
from huginn_confirmation import make_items,PLAN,dump
from ablation8_blind_eval import build_specs
from ouro_kv_mechanisms import forward_prefix_query
from summarize_huginn import contrast
TERMS=[(.5,'a','a'),(-.5,'b','a'),(.5,'b','b'),(-.5,'a','b')]

@torch.no_grad()
def evaluate(raw,items,kv):
    rows=[]
    for tr in items:
        row={'index':tr['index'],'ids':tr['ids'],'q':{}}
        pi=torch.tensor([tr['pids']],device='cuda')
        for key in ('a','b'):
            qi=torch.tensor([tr['queries'][key]],device='cuda')
            lg=forward_prefix_query(raw,pi,qi,kv_mode=kv,exit_step=3)[0,-1]
            p=lg.float().softmax(-1);vals,idx=p.topk(20)
            vals,idx=vals.tolist(),idx.tolist()
            row['q'][key]={'p':{k:p[t].item() for k,t in tr['ids'].items()},'top20_ids':idx,'top20_p':vals,
                            'missing_ub':max(0.,min(vals[-1],1.-sum(vals)))}
        rows.append(row)
    return rows

def main():
    root=Path(os.environ['HUGINN_REPLICATION_OUT']); out=root/'ouro_singleton';out.mkdir(exist_ok=True)
    basepath=os.environ['OURO_BASE'];tok=AutoTokenizer.from_pretrained(basepath,trust_remote_code=True)
    dom,_=build_specs(tok);items=make_items(tok,dom,32,PLAN['trajectory_seed'],64)
    threshold=json.loads((Path(__file__).parent/'secondary_threshold.json').read_text())['strict_top20_C_threshold']
    prior=json.loads((root/'ouro_truncation'/'summary.json').read_text())
    old=json.loads((root/'ouro_control'/'summary.json').read_text())
    adapters=[(name,'full',root/'ouro_truncation'/name,stats['C_lo'],stats['C_hi']) for name,stats in sorted(prior.items())]
    adapters.extend((name, 'mean_kv' if 'mean_kv' in name else 'full',Path(os.environ['OURO_ADAPTER_DIR'])/name,stats['32']['C_lo'],stats['32']['C_hi']) for name,stats in sorted(old.items()))
    assert len(adapters)==12
    results={}
    for name,kv,path,bl,bh in adapters:
        base=AutoModelForCausalLM.from_pretrained(basepath,trust_remote_code=True,torch_dtype=torch.bfloat16,device_map='cuda')
        model=PeftModel.from_pretrained(base,str(path));model.eval()
        rows=evaluate(model.base_model.model,items,kv);lo,hi=contrast(rows,TERMS)
        dump(out/f'{name}.json',rows)
        results[name]={'C_lo':lo,'C_hi':hi,'original_batch_C_lo':bl,'original_batch_C_hi':bh,
                       'fixed_threshold_prediction':'quarter' if lo>threshold else ('full' if hi<threshold else 'abstain')}
        dump(out/'summary.json',results)
        print('SINGLETON',name,lo,hi,'batch',bl,bh,flush=True)
        del model,base;torch.cuda.empty_cache()
    print('SINGLETON_COMPLETE',flush=True)
if __name__=='__main__':main()
