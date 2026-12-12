"""Evaluate the frozen off-target contrast on 6 existing Ouro adapters."""
import os
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from huginn_confirmation import make_items, PLAN, dump, statistic
from ablation8_blind_eval import build_specs
from ouro_kv_mechanisms import forward_prefix_query, forward_prefix_query_batched
from stage_bc_train_eval import collate_batch

@torch.no_grad()
def evaluate(raw,tok,items,kv):
    pad=tok.eos_token_id
    rows=[{'index':item['index'],'ids':item['ids'],'q':{}} for item in items]
    for name in ('clean','gt','swap','a','b','wvar'):
        for start in range(0,len(items),8):
            chunk=items[start:start+8]
            encoded=[(x['pids'],x['queries'][name],x['ids']['new']) for x in chunk]
            pi,pm,qi,qm,last,targets=(x.to('cuda') for x in collate_batch(encoded,pad))
            out=forward_prefix_query_batched(raw,pi,pm,qi,qm,kv,3)
            p=out[torch.arange(len(chunk),device='cuda'),last].float().softmax(-1)
            vals,idx=p.topk(20,dim=-1)
            for j,item in enumerate(chunk):
                vs,ix=vals[j].tolist(),idx[j].tolist()
                rows[start+j]['q'][name]={'p':{k:p[j,v].item() for k,v in item['ids'].items()},
                   'top20_ids':ix,'top20_p':vs,'missing_ub':max(0.,min(vs[-1],1.-sum(vs)))}
    # Independent singleton scores check correct position and attention alignment.
    sample=items[0]; prefix=torch.tensor([sample['pids']],device='cuda')
    deltas=[]
    for name in ('gt','a','b'):
        query=torch.tensor([sample['queries'][name]],device='cuda')
        p=forward_prefix_query(raw,prefix,query,kv_mode=kv,exit_step=3)[0,-1].float().softmax(-1)
        deltas.extend(abs(rows[0]['q'][name]['p'][w]-p[t].item()) for w,t in sample['ids'].items())
    return rows,max(deltas)

def main():
    out=Path(os.environ['HUGINN_REPLICATION_OUT'])/'ouro_control'; out.mkdir(exist_ok=True)
    base_path=os.getenv('OURO_BASE','/personal_fast_storage/research/loop_reverse_eng/models/Ouro-1.4B')
    adapters=Path(os.getenv('OURO_ADAPTER_DIR','/root/loop_reverse_eng_runs/confirm12/ckpts'))
    tok=AutoTokenizer.from_pretrained(base_path,trust_remote_code=True)
    dom,_=build_specs(tok)
    items={d:make_items(tok,dom,d,PLAN['trajectory_seed'],64) for d in (20,32)}
    dump(out/'fixtures.json',items)
    results={}
    for seed in (303,404,505):
        for kv in ('full','mean_kv'):
            run=f'plain_matched__{kv}__s{seed}'
            base=AutoModelForCausalLM.from_pretrained(base_path,trust_remote_code=True,torch_dtype=torch.bfloat16,device_map='cuda')
            model=PeftModel.from_pretrained(base,str(adapters/run))
            model.eval()
            results[run]={}
            for d,traces in items.items():
                reads,delta=evaluate(model.base_model.model,tok,traces,kv)
                dump(out/f'{run}_d{d}.json',reads)
                stats=statistic(reads); stats['singleton_batch_max_abs_p']=delta
                results[run][str(d)]=stats
                print(run,d,'C',stats['C_lo'],stats['C_hi'],'D',stats['D_swap'],'delta',delta,flush=True)
            dump(out/'summary.json',results)
            del model,base;torch.cuda.empty_cache()
    print('OURO_CONTROL_COMPLETE',flush=True)
if __name__=='__main__':main()
