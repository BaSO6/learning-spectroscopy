"""Prospective cross-family test of the fixed Huginn criterion on Ouro R=4."""
import json, os, math, time, random
from pathlib import Path
from unittest.mock import patch
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model
from huginn_confirmation import make_items, PLAN, dump, statistic
from ouro_control import evaluate
from ablation8_blind_eval import build_specs, build_train_corpus
from ouro_kv_mechanisms import forward_prefix_query_batched, SimpleUTCache
from stage_bc_train_eval import collate_batch

def install_depth_control(raw):
    """Preserve all 4 forward calls. The mask only applies inside shared decoder layers."""
    assert raw.model.total_ut_steps==4
    state={'k':4}
    for layer in raw.model.layers:
        forward=layer.forward
        def with_truncated_gradient(*args,_forward=forward,**kwargs):
            ut=kwargs['current_ut']
            with torch.set_grad_enabled(torch.is_grad_enabled() and ut>=4-state['k']):
                return _forward(*args,**kwargs)
        layer.forward=with_truncated_gradient
    return state

def run_forward(raw,samples,pad):
    pi,pm,qi,qm,last,target=(z.to('cuda') for z in collate_batch(samples,pad))
    outputs=forward_prefix_query_batched(raw,pi,pm,qi,qm,'full',3)
    return outputs[torch.arange(len(samples),device='cuda'),last].float(),target

def audit(model,raw,state,samples,pad):
    p=next(p for n,p in raw.named_parameters() if 'layers.0.' in n and 'q_proj.lora_B' in n)
    modes={}
    cache_audit={}
    for k in (1,4):
        state['k']=k;model.zero_grad(set_to_none=True);flags=[]
        h=raw.model.layers[0].register_forward_hook(lambda m,args,o:flags.append(bool(o.requires_grad)))
        prior=SimpleUTCache.update
        collected=[]
        def inspect_update(cache,ks,vs,idx,cache_kwargs=None):
            if int(idx)%len(raw.model.layers)==0:
                for v in (ks,vs):
                    if v.requires_grad:v.retain_grad()
                collected.append((int(idx)//len(raw.model.layers),ks,vs))
            return prior(cache,ks,vs,idx,cache_kwargs)
        with patch.object(SimpleUTCache,'update',inspect_update):
            logits,tgt=run_forward(raw,samples[:1],pad)
        h.remove()
        F.cross_entropy(logits,tgt).backward()
        modes[k]=(logits.detach().cpu(),p.grad.detach().float().cpu(),flags)
        entries=[{'ut':ut,'key_grad_on':ks.requires_grad,'val_grad_on':vs.requires_grad,
                  'key_grad_norm':ks.grad.float().norm().item() if ks.grad is not None else 0.,
                  'val_grad_norm':vs.grad.float().norm().item() if vs.grad is not None else 0.}
                 for ut,ks,vs in collected]
        assert [e['ut'] for e in entries]==[0,1,2,3]*2
        for e in entries:
            expected=e['ut']>=4-k
            assert e['key_grad_on']==e['val_grad_on']==expected
            assert bool(e['key_grad_norm'])==bool(e['val_grad_norm'])==expected
        cache_audit[k]=entries
    a,b=modes[1],modes[4]
    res={'cache_KV_prefix_then_query_at_layer0':cache_audit,'max_abs_logit':(a[0]-b[0]).abs().max().item(),'K1_flags':a[2],'K4_flags':b[2],
         'K1_q_loraB_grad_norm':a[1].norm().item(),'K4_q_loraB_grad_norm':b[1].norm().item(),
         'gradient_cosine':F.cosine_similarity(a[1].flatten()[None],b[1].flatten()[None]).item()}
    assert res['max_abs_logit']==0 and a[2]==[False,False,False,True]*2 and b[2]==[True]*8
    assert a[1].norm()>0 and b[1].norm()>0
    model.zero_grad(set_to_none=True)
    return res

def main():
    out=Path(os.environ['HUGINN_REPLICATION_OUT'])/'ouro_truncation'; out.mkdir(exist_ok=True)
    spec=json.loads((Path(__file__).parent/'secondary_threshold.json').read_text())
    threshold=spec['strict_top20_C_threshold']
    dump(out/'protocol.json',{'R':4,'K':[1,4],'seeds':[812,813,814], 'primary_distance':32,
        'n':64,'rows':960,'lr':5e-5,'warmup':15,'updates':120,'kv':'full','threshold':threshold,
        'prediction':'quarter-depth K1 increases C relative to full K4; C_lo > fixed t labels quarter-depth, C_hi < t full-depth, else abstain.'})
    base_path=os.environ['OURO_BASE']
    tok=AutoTokenizer.from_pretrained(base_path,trust_remote_code=True)
    dom,_=build_specs(tok)
    probes=make_items(tok,dom,32,PLAN['trajectory_seed'],64)
    short=make_items(tok,dom,4,PLAN['calibration_seed'],40)
    short_samples=[(item['pids'],item['queries']['clean'],item['ids']['new']) for item in short]
    summary={}
    for seed in (812,813,814):
        ordered=build_train_corpus('plain_matched',dom,[],seed*17)[:960]
        samples=[]
        for r in ordered:
            p=tok.encode(r['prefix'],add_special_tokens=False);q=tok.encode(r['query'],add_special_tokens=False)
            ans=tok.encode(r['query']+r['answer'],add_special_tokens=False)
            assert ans[:-1]==q
            samples.append((p,q,ans[-1]))
        indices=list(range(960));random.Random(seed).shuffle(indices)
        for k in (1,4):
            name=f's{seed}_k{k}'
            torch.manual_seed(seed)
            base=AutoModelForCausalLM.from_pretrained(base_path,trust_remote_code=True,torch_dtype=torch.bfloat16,device_map='cuda')
            model=get_peft_model(base,LoraConfig(r=16,lora_alpha=32,lora_dropout=0.0,
                target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'],bias='none',task_type='CAUSAL_LM'))
            raw=model.base_model.model; state=install_depth_control(raw)
            if not (out/'audit.json').exists():dump(out/'audit.json',audit(model,raw,state,samples,tok.eos_token_id))
            state['k']=k; model.train()
            opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=5e-5,weight_decay=.01)
            def factor(s):
                return (s+1)/15. if s<15 else .1+.9*.5*(1+math.cos(math.pi*min(1.,(s-15)/105.)))
            lr_sched=torch.optim.lr_scheduler.LambdaLR(opt,factor)
            loss_window=[];log={};start=time.monotonic()
            for step in range(1,121):
                batch=[samples[idx] for idx in indices[8*(step-1):8*step]]
                opt.zero_grad(set_to_none=True)
                lg,y=run_forward(raw,batch,tok.eos_token_id)
                loss=F.cross_entropy(lg,y);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                opt.step();lr_sched.step();loss_window.append(loss.item())
                if step%20==0:
                    log[str(step)]=sum(loss_window)/len(loss_window);loss_window=[]
                    print('TRAIN',name,step,log[str(step)],'seconds',round(time.monotonic()-start),flush=True)
            model.save_pretrained(out/name,safe_serialization=True)
            state['k']=4;model.eval()
            with torch.no_grad():
                probs=[]
                for j in range(0,len(short_samples),8):
                    lg,y=run_forward(raw,short_samples[j:j+8],tok.eos_token_id)
                    probs.extend(lg.softmax(-1).gather(1,y[:,None]).flatten().tolist())
                rows,batch_delta=evaluate(raw,tok,probes,'full')
            dump(out/f'{name}_d32.json',rows)
            stats=statistic(rows); stats.update({'loss_20step':log,'p_clean_short':sum(probs)/len(probs),
                'singleton_batch_max_abs_p':batch_delta, 'label':'quarter' if k==1 else 'full'})
            stats['prediction']='quarter' if stats['C_lo']>threshold else ('full' if stats['C_hi']<threshold else 'abstain')
            summary[name]=stats;dump(out/'summary.json',summary)
            print('EVAL',name,stats['C_lo'],stats['C_hi'],stats['D_swap'],stats['prediction'],flush=True)
            del model,base,raw,opt,lr_sched;torch.cuda.empty_cache()
    print('OURO_TRUNCATION_COMPLETE',flush=True)
if __name__=='__main__':main()
