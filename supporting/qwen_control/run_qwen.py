"""Three natural non-recurrent endpoints and a matched first-slot-copy counterexample."""
import csv
import gzip
import json
import random
import time
from pathlib import Path
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM,AutoTokenizer
from peft import PeftModel
from phase2_training import QWEN_DIR, train_exact, build_qwen_gen_dom
from ablation8_blind_eval import build_train_corpus
from huginn_confirmation import make_items,statistic

OUT=Path('results'); THR=.023815090766599087

def write_json(p,x):
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(x,indent=2));tmp.replace(p)

def batch(records,pad):
    n=len(records); mx=max(len(x) for x,ans in records)
    ids=torch.full((n,mx),pad,dtype=torch.long);mask=torch.zeros_like(ids); last=[];y=[]
    for i,(x,ans) in enumerate(records): ids[i,:len(x)]=torch.tensor(x);mask[i,:len(x)]=1;last.append(len(x)-1);y.append(ans)
    return [t.cuda() for t in (ids,mask,torch.tensor(last),torch.tensor(y))]

@torch.inference_mode()
def observe(model,tok,items,run):
    model.eval(); reads=[{'index':i['index'],'ids':i['ids'],'q':{}} for i in items]
    target_idx=torch.arange(8,device='cuda')
    for q in ['clean','gt','swap','a','b','wvar']:
        for s in range(0,len(items),8):
            chunk=items[s:s+8]; rec=[(t['pids']+t['queries'][q],t['ids']['new']) for t in chunk]; ids,msk,last,_=batch(rec,tok.eos_token_id)
            logits=model(input_ids=ids,attention_mask=msk,use_cache=False).logits[target_idx[:len(chunk)],last].float();ps=logits.softmax(-1);val,ix=ps.topk(20,dim=-1)
            for j,t in enumerate(chunk):
                vs,idxs=val[j].tolist(),ix[j].tolist(); reads[s+j]['q'][q]={'p':{k:float(ps[j,v]) for k,v in t['ids'].items()},'top20_ids':idxs,'top20_p':vs,'missing_ub':max(0.,min(vs[-1],1-sum(vs)))}
    with gzip.open(OUT/f'{run}_top20.json.gz','wt',compresslevel=4) as f:json.dump(reads,f,separators=(',',':'))
    agg=statistic(reads); agg['rule']='K2-like' if agg['C_lo']>THR else 'below' if agg['C_hi']<THR else 'abstain';print(run,'C',agg['C_lo'],agg['C_hi'],'pclean',agg['p_new_clean'],flush=True);return agg


def extra_data(tok,dom):
    out=[];meta=[]
    for d in [4,9,16,20]:
        for j,t in enumerate(make_items(tok,dom,d,731703+d,96)):
            q=('a' if j%2==0 else 'b') if j<24 else 'clean'; clean=t['ids']['new']; copy=t['ids'][q] if j<24 else clean
            x=t['pids']+t['queries'][q];out.append((x,copy,clean));meta.append(dict(d=d,index=t['index'],q=q,input_ids=x,copy_target=copy,truth_target=clean))
    shuffled=list(range(len(out)));random.Random(607111).shuffle(shuffled)
    write_json(OUT/'paired_target_examples.json',[meta[i] for i in shuffled]);return [out[i] for i in shuffled]


def extra(model,tok,data,copy):
    model.train();opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=5e-5,weight_decay=.01);losses=[]
    for s in range(0,len(data),8):
        rec=[(x,a if copy else b) for x,a,b in data[s:s+8]];ids,msk,last,y=batch(rec,tok.eos_token_id);opt.zero_grad(set_to_none=True)
        lg=model(input_ids=ids,attention_mask=msk,use_cache=False).logits[torch.arange(len(rec),device='cuda'),last].float();loss=F.cross_entropy(lg,y);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step();losses.append(float(loss.detach()))
    return sum(losses)/len(losses)

def main():
    OUT.mkdir(exist_ok=True); (OUT/'adapters').mkdir(exist_ok=True)
    tok=AutoTokenizer.from_pretrained(QWEN_DIR); dom=build_qwen_gen_dom(tok); items=make_items(tok,dom,32,310012,64);write_json(OUT/'fixtures_d32.json',items)
    for t in items:
        for q in t['queries'].values(): assert tok.encode(t['prefix']+tok.decode(q),add_special_tokens=False)==t['pids']+q
    summary={};sr=OUT/'summary.json'
    if sr.exists():summary=json.loads(sr.read_text())
    for seed,lr in [(303,5e-5),(404,5e-5),(606,2e-5)]:
        r=f'natural_s{seed}'; path=OUT/'adapters'/r
        if r in summary:continue
        rows=build_train_corpus('plain_matched',dom,[],seed=seed*17);assert len(rows)==1440
        if (path/'adapter_model.safetensors').exists():
            base=AutoModelForCausalLM.from_pretrained(QWEN_DIR,torch_dtype=torch.bfloat16,device_map='cuda');model=PeftModel.from_pretrained(base,str(path));del base
        else:
            model=train_exact(r,rows,tok,lr=lr,epochs=2,batch_size=8,seed=seed);model.save_pretrained(path)
        summary[r]=dict(seed=seed,lr=lr,training='original_phase2',**observe(model,tok,items,r));write_json(sr,summary);del model;torch.cuda.empty_cache()
    pairs=extra_data(tok,dom)
    for cp in [False,True]:
        r='intentional_copy' if cp else 'matched_truth';path=OUT/'adapters'/r
        if r in summary:continue
        torch.manual_seed(607111);base=AutoModelForCausalLM.from_pretrained(QWEN_DIR,torch_dtype=torch.bfloat16,device_map='cuda');model=PeftModel.from_pretrained(base,str(OUT/'adapters'/'natural_s303'),is_trainable=True)
        los=extra(model,tok,pairs,cp); model.save_pretrained(path)
        summary[r]=dict(seed=303,lr=5e-5,training='counterexample' if cp else 'truth_control',steps=48,copy_examples=96 if cp else 0,loss=los,**observe(model,tok,items,r));write_json(sr,summary);del model,base;torch.cuda.empty_cache()
    print('COMPLETE',flush=True)
if __name__=='__main__':main()
