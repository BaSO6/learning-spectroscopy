"""Cache edit factorial, batch-matched counterfactuals on six actual Ouro adapters."""
import gzip
import json
import os
import random
import time
from pathlib import Path
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM,AutoTokenizer
from ablation8_blind_eval import build_specs
from ouro_kv_mechanisms import SimpleUTCache,forward_prefix_query_batched
from stage_bc_train_eval import collate_batch

BASE=os.getenv('OURO_BASE','/home/ma-user/.cache/huggingface/hub/models--ByteDance--Ouro-1.4B/snapshots/574fa66cb8bf5abdc979642d01cf2b79b16bfab1')
CKPTS=Path(os.getenv('OURO_ADAPTER_DIR','/home/ma-user/work/fish_ouro_20261202/ckpts'))
OUT=Path('results'); MODES=['F','K','V','KV','FAR']; QUESTIONS=['clean','gt','swap','foil']; DISTS=[4,20,32]; BATCH=8


def fixture(tok):
    dom,_=build_specs(tok); values=dom['values']; ids=dom['value_token_ids']; rng=random.Random(921307); items=[]
    for i in range(24):
        regs=['r1','r2','r3']; rng.shuffle(regs); target,a,b=regs
        old,m1,m2,new,foil,off=rng.sample(values,6)
        init={target:old,a:rng.choice(values),b:rng.choice(values)}
        prefix=['[GEN]','INIT '+' '.join(f'{k}={init[k]}' for k in sorted(regs))]
        for v in [m1,m2,new]:
            prefix.extend([f'SET {rng.choice([a,b])}={rng.choice(values)}',f'SET {target}={v}'])
        tail=[(rng.choice([a,b]),rng.choice(values)) for _ in range(32)]
        queries={'clean':f'\nQuery NEW({target}). Answer:'}
        for name,val in [('gt',old),('swap',new),('foil',foil)]: queries[name]=f'\nQuery OLD|NEW({target}). Answer: OLD= {val} | NEW='
        qids={k:tok.encode(q,add_special_tokens=False) for k,q in queries.items()}
        for k,q in queries.items():
            for v in [old,new,foil]: assert tok.encode(q+' '+v,add_special_tokens=False)==qids[k]+[ids[v]]
        for d in DISTS:
            for conflict in (0,1):
                seq=prefix+[f'SET {k}={v}' for k,v in tail[:d-1]]+[f'SET {tail[d-1][0]}={old if conflict else foil}']; text='\n'.join(seq)
                items.append(dict(i=i,d=d,conflict=conflict,text=text,prefix=tok.encode(text,add_special_tokens=False),queries=queries,qids=qids,ids={'old':ids[old],'new':ids[new],'foil':ids[foil]},values={'old':old,'new':new,'foil':foil}))
    return sorted(items,key=lambda t:(t['d'],t['conflict'],t['i']))


def tensors(batch,pad):
    # Logical stacking [prefix0 × each question, prefix1 × each question, ...].
    data=[(item['prefix'],item['qids'][q],item['ids']['new']) for item in batch for q in QUESTIONS]
    return [t.cuda() for t in collate_batch(data,pad)]


def transform(raw,cache,mode,pm):
    layers=raw.config.num_hidden_layers; rounds=raw.config.total_ut_steps; c=SimpleUTCache(layers*rounds)
    far=(pm.bool() & ((pm.sum(-1,keepdim=True)-pm.cumsum(-1))>=64))[:,None,:,None]
    for kind in ('key','value'):
        src=getattr(cache,f'{kind}_cache'); dst=[None]*len(src); active=mode in (('K','KV','FAR') if kind=='key' else ('V','KV','FAR'))
        for l in range(layers):
            idx=[r*layers+l for r in range(rounds)]
            ave=torch.stack([src[i] for i in idx]).mean(0) if active else None
            for h in idx:
                t=src[h] if not active else (torch.where(far,ave,src[h]) if mode=='FAR' else ave)
                dst[h]=t.repeat_interleave(len(QUESTIONS),dim=0)
        setattr(c,f'{kind}_cache',dst)
    return c


def read(raw,ci,pi,pm,qi,qm,last):
    qn=qi.shape[1]; pn=pi.shape[1]; rng=torch.arange(qn,device=qi.device)
    _,states,_=raw.model(input_ids=qi,attention_mask=torch.cat([pm,qm],1),position_ids=pm.sum(1,keepdim=True)+rng[None,:],past_key_values=ci,use_cache=True,cache_position=rng+pn)
    return raw.lm_head(states[-1][torch.arange(len(last),device=last.device),last]).float().softmax(-1)


@torch.inference_mode()
def main():
    OUT.mkdir(exist_ok=True); tok=AutoTokenizer.from_pretrained(BASE,trust_remote_code=True); items=fixture(tok)
    (OUT/'fixtures.json').write_text(json.dumps(items)); pad=tok.eos_token_id
    base=AutoModelForCausalLM.from_pretrained(BASE,trust_remote_code=True,torch_dtype=torch.bfloat16,device_map='cuda'); model=None; st=time.time()
    for seed in [303,404,505]:
        for train in ['full','mean_kv']:
            run=f'plain_matched__{train}__s{seed}'; target=OUT/f'{run}.jsonl.gz'
            if target.exists():continue
            if model is None: model=PeftModel.from_pretrained(base,str(CKPTS/run),adapter_name=run)
            else: model.load_adapter(str(CKPTS/run),adapter_name=run)
            model.set_adapter(run);model.eval();raw=model.base_model.model; qc=[]
            with gzip.open(str(target)+'.part','wt',compresslevel=3) as out:
                for start in range(0,len(items),BATCH):
                    batch=items[start:start+BATCH]; pi,pm,qi,qm,last,_=tensors(batch,pad)
                    p0,m0=pi[::len(QUESTIONS)].contiguous(),pm[::len(QUESTIONS)].contiguous(); pos=(m0.cumsum(-1)-1).clamp(min=0)
                    cache=SimpleUTCache(raw.config.num_hidden_layers*raw.config.total_ut_steps)
                    pre,_,_=raw.model(input_ids=p0,attention_mask=m0,position_ids=pos,past_key_values=cache,use_cache=True); cache=pre.past_key_values
                    for mode in MODES:
                        c=transform(raw,cache,mode,m0)
                        for h in (0,raw.config.num_hidden_layers): assert c.key_cache[h].shape[0]==len(batch)*len(QUESTIONS)
                        probs=read(raw,c,pi,pm,qi,qm,last); del c
                        vals,ix=probs.topk(20,dim=-1); vals=vals.tolist(); ix=ix.tolist()
                        ids=torch.tensor([[item['ids'][k] for k in ['new','old','foil']] for item in batch for q in QUESTIONS],device='cuda'); exact=probs.gather(-1,ids).tolist()
                        for j,(top,idx,ex) in enumerate(zip(vals,ix,exact)):
                            item=batch[j//len(QUESTIONS)]; q=QUESTIONS[j%len(QUESTIONS)]
                            row={k:item[k] for k in ['i','d','conflict','ids']};row.update(run=run,seed=seed,train=train,mode=mode,q=q,top20_ids=idx,top20_p=top,p_full=dict(zip(['new','old','foil'],ex)))
                            out.write(json.dumps(row,separators=(',',':'))+'\n')
                        if start==0 and mode in ('F','KV'):
                            # Compare batch-matched library forward, including left pad & final slot position.
                            ref=forward_prefix_query_batched(raw,pi[:4],pm[:4],qi[:4],qm[:4],{'F':'full','KV':'mean_kv'}[mode],3)[torch.arange(4,device='cuda'),last[:4]].float().softmax(-1)
                            err=(ref-probs[:4]).abs().max().item();qc.append(dict(mode=mode,first4_max_abs=err)); print(run,mode,'audit',err,flush=True)
                        del probs
                print(run,'done',round(time.time()-st,1),flush=True)
            os.replace(str(target)+'.part',target);(OUT/f'{run}_qa.json').write_text(json.dumps(qc,indent=2))
    print('COMPLETE',flush=True)

if __name__=='__main__':main()
