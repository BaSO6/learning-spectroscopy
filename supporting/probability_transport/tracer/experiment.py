"""CPU protocol checks, matched answer-only SFT and frozen-depth event scoring on Ouro."""
import argparse,hashlib,json,re,time
from pathlib import Path
import numpy as np
import torch
from torch.nn.functional import cross_entropy
from transformers import AutoTokenizer,AutoModelForCausalLM
from peft import get_peft_model,LoraConfig,PeftModel
from ouro_kv_mechanisms import SimpleUTCache
from design import HERE,SEEDS,ARMS,form,verify,prompt,answer,logsums
import os
BASE=os.environ['OURO_BASE']
def render(s):return ' '+s[0]+' '+s[1]+' '+s[2]+s[3]
def filehash(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def init_data():
    return json.loads((HERE/'design.json').read_text()),AutoTokenizer.from_pretrained(BASE,trust_remote_code=True)
def enc(tok,s):return tok.encode(s,add_special_tokens=False)
def ids_for(tok,s):
    return [enc(tok,' '+x)[0] for x in s[:3]]+[enc(tok,s[3])[0]]
def preflight():
    data,tok=init_data(); checks={}; pools={}
    for seed in SEEDS:
        for arm in ARMS:
            nt=0; tids=[]; rows=data['train'][str(seed)][arm]
            for row in rows:
                q=row['q']; s=row['solution']; p=prompt(q,q['swap'])
                y=ids_for(tok,s); xx=enc(tok,p)
                assert xx+y==enc(tok,p+render(s)) and len(y)==4
                assert verify(q,s)[2];nt+=len(y);tids.append(len(xx))
            checks[f'{seed}.{arm}']=[len(rows),nt,min(tids),max(tids)]
        for a in ('B','B0'):
            pools[a]=[[enc(tok,prompt(row['q'],row['q']['swap'])+render(form(t,v,answer(row['q']))))
                       for t in (0,1) for v in (0,1)] for row in data['train'][str(seed)][a]]
        assert pools['B']==pools['B0']
    for q in data['held']:
        for swap in (0,1):
            p=prompt(q,swap)
            for t in (0,1):
                for v in (0,1):
                    s=form(t,v,answer(q));assert enc(tok,p)+ids_for(tok,s)==enc(tok,p+render(s))
    (HERE/'token_audit.json').write_text(json.dumps(dict(train=checks,held_templates=512,matched_pools=True),indent=2))
def verify_seal():
    for line in (HERE/'frozen.sha256').read_text().splitlines():
        h,f=line.split(None,1);assert filehash(HERE/f.strip())==h, f
def base_model():
    return AutoModelForCausalLM.from_pretrained(BASE,trust_remote_code=True,torch_dtype=torch.bfloat16,device_map='cuda')
def padded(rows,pad,left=False):
    ids=torch.full((len(rows),max(map(len,rows))),pad,device='cuda',dtype=torch.long)
    mask=torch.zeros_like(ids)
    for i,row in enumerate(rows):
        start=ids.size(1)-len(row) if left else 0
        ids[i,start:start+len(row)]=torch.tensor(row,device=ids.device)
        mask[i,start:start+len(row)]=1
    return ids,mask
def train(seed,arm):
    verify_seal();data,tok=init_data(); dest=HERE/'adapters'/f'{seed}_{arm}'
    if (dest/'finished.json').exists():return
    torch.manual_seed(seed); net=base_model()
    model=get_peft_model(net,LoraConfig(r=8,lora_alpha=16,lora_dropout=0,target_modules=['q_proj','v_proj'],
                          bias='none',task_type='CAUSAL_LM')); raw=model.base_model.model;model.train()
    rows=data['train'][str(seed)][arm];rng=np.random.default_rng(seed+819)
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=0.00012,weight_decay=0)
    body=[enc(tok,prompt(row['q'],row['q']['swap'])) for row in rows]
    y=[ids_for(tok,row['solution']) for row in rows];losses=[]
    for epoch in range(2):
        order=rng.permutation(len(rows))
        for batch in order.reshape(-1,8):
            ids,mask=padded([body[i]+y[i][:-1] for i in batch],tok.eos_token_id)
            _,hs,_=raw.model(input_ids=ids,attention_mask=mask,use_cache=False)
            pos=torch.tensor([len(body[i])-1 for i in batch],device='cuda')[:,None]+torch.arange(4,device='cuda')
            h=hs[-1][torch.arange(len(batch),device='cuda')[:,None],pos]
            logits=raw.lm_head(h).float()
            target=torch.tensor([y[i] for i in batch],device='cuda')
            loss=cross_entropy(logits.flatten(0,1),target.flatten())
            opt.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);opt.step()
            losses.append(loss.item())
    model.save_pretrained(dest,safe_serialization=True)
    (dest/'finished.json').write_text(json.dumps(dict(seed=seed,arm=arm,loss=losses,examples=512,updates=64,
             supervised_tokens=2048,hash=filehash(dest/'adapter_model.safetensors'))))
    print('TRAIN',seed,arm,np.mean(losses[-8:]),flush=True)

def expand_cache(c,reps):
    o=SimpleUTCache(96)
    for name in ('key_cache','value_cache'):
        setattr(o,name,[t.repeat_interleave(reps,0) for t in getattr(c,name)])
    return o
def pstats(z,idx):
    # logits [...,V], idx broadcast with leading axes matched.
    logp=z.float().log_softmax(-1); lp=logp.gather(-1,idx).squeeze(-1)
    top,ti=logp.topk(5,-1);seen=ti.eq(idx).any(-1)
    cap=torch.minimum(top[...,-1].exp(),(1-top.exp().sum(-1)).clamp_min(0))
    upper=torch.where(seen,lp,cap.clamp_min(1e-38).log())
    entropy=-(logp.exp()*logp).sum(-1)
    hot=(z.float()/2).log_softmax(-1).gather(-1,idx).squeeze(-1)
    return torch.stack((lp,hot,seen.float(),upper,entropy),-1)

@torch.inference_mode()
def evaluate(seed,arm):
    verify_seal();data,tok=init_data();dest=HERE/'observations';dest.mkdir(exist_ok=True)
    name='base' if seed==0 else f'{seed}_{arm}'
    if (dest/(name+'.npz')).exists():return
    raw=base_model().eval()
    if seed:
        path=HERE/'adapters'/name
        m=PeftModel.from_pretrained(raw,path).eval();raw=m.base_model.model
    questions=data['held']; records=[];free=[]
    for start in range(0,len(questions),4):
        local=questions[start:start+4]; seq=[(start+i,sw,q) for i,q in enumerate(local) for sw in (0,1)]
        ids,mask=padded([enc(tok,prompt(q,sw)) for _,sw,q in seq],tok.eos_token_id,left=True)
        pos=(mask.cumsum(-1)-1).clamp_min(0);cache=SimpleUTCache(96)
        _,hs,_=raw.model(input_ids=ids,attention_mask=mask,position_ids=pos,past_key_values=cache,use_cache=True)
        z0=torch.stack([raw.lm_head(h[:,-1]) for h in hs],1)
        candidates=torch.tensor([[ids_for(tok,form(t,v,answer(q))) for t in (0,1) for v in (0,1)] for _,_,q in seq],device='cuda')
        b=len(seq);zstart=z0[:,:,None,:].expand(-1,-1,4,-1)
        a=pstats(zstart,candidates[:,None,:,0,None].expand(-1,4,-1,-1))
        subseq=candidates[:,:,:3].reshape(-1,3); mp=mask.repeat_interleave(4,0)
        sp=torch.arange(3,device='cuda')
        _,sh,_=raw.model(input_ids=subseq,attention_mask=torch.cat([mp,torch.ones_like(subseq)],1),
                     position_ids=mp.sum(-1,keepdim=True)+sp,cache_position=ids.size(1)+sp,past_key_values=expand_cache(cache,4),use_cache=True)
        fields=[]
        for r,h in enumerate(sh):
            stats=pstats(raw.lm_head(h),candidates[:,:,1:].reshape(-1,3,1)).reshape(b,4,3,5)
            fields.append(torch.cat((a[:,r,:,None,:],stats),2))
        records.append(torch.stack(fields,1).cpu().numpy())
        # One paired template, every eighth question, each depth greedily decodes four tokens on open vocabulary.
        if start%8==0:
            ci=SimpleUTCache(96)
            for field in ('key_cache','value_cache'):
                setattr(ci,field,[t[:1].repeat_interleave(4,0) for t in getattr(cache,field)])
            digits=z0[0].argmax(-1)[:,None]; all_ids=[digits[:,0]]
            for step in range(3):
                mm=torch.cat([mask[:1].expand(4,-1),torch.ones(4,step+1,device='cuda',dtype=mask.dtype)],1)
                _,hidden,_=raw.model(input_ids=digits,attention_mask=mm,
                              position_ids=(mask[:1].sum()+step).expand(4,1),cache_position=torch.tensor([ids.size(1)+step],device='cuda'),
                              past_key_values=ci,use_cache=True)
                hh=torch.stack([h[r,0] for r,h in enumerate(hidden)])
                digits=raw.lm_head(hh).argmax(-1)[:,None];all_ids.append(digits[:,0])
            all_ids=torch.stack(all_ids,1).tolist()
            for r,ix in enumerate(all_ids):
                txt=tok.decode(ix);pat=re.fullmatch(r'\s*([AB])\s+([XY])\s+([XY])\s*([0-3])\s*',txt)
                result=verify(local[0],pat.groups()) if pat else None
                ambiguity=bool(re.search(r'\bor\b|either|both',txt,re.I))
                refusal=bool(re.search(r'cannot|sorry|refus|unable',txt,re.I))
                category=('correct' if result[2] else 'wrong') if result else ('refusal' if refusal else 'ambiguous' if ambiguity else 'invalid')
                free.append(dict(q=start,r=r+1,text=txt,ids=ix,category=category))
    all_fields=np.concatenate(records).reshape(256,2,4,4,4,5)
    assert np.isfinite(all_fields).all()
    (dest/(name+'_free.json')).write_text(json.dumps(free))
    np.savez_compressed(dest/(name+'.npz'),fields=all_fields)
    print('EVAL',name,flush=True)
if __name__=='__main__':
    import sys
    if sys.argv[1]=='preflight':preflight()
    elif sys.argv[1]=='train': train(int(sys.argv[2]),sys.argv[3])
    else:evaluate(int(sys.argv[2]),sys.argv[3])
