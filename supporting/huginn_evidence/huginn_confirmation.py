"""Huginn 8 forward recurrences. Run inside the original public-model environment."""
import os, sys, math, json, random, time, hashlib
from pathlib import Path
from collections import defaultdict
from statistics import mean
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model
from peft.utils import get_peft_model_state_dict, set_peft_model_state_dict
from safetensors.torch import save_file, load_file

sys.path.insert(0, str(Path(__file__).parent / 'legacy_src'))
from phase3_huginn import HUGINN_DIR, SimpleHuginnCache, aggregate_huginn_cache, build_huginn_gen_dom, forward_huginn_two_stage
from ablation8_blind_eval import build_train_corpus
from phase1_cross_lr_d32 import build_probe_at_d

OUT = Path(os.environ['HUGINN_REPLICATION_OUT'])
PLAN = {'seeds':[711,712,713,714,715], 'K':[2,8], 'forward_steps':8, 'cache':'full',
        'specificity_control': {'kv':'mean_kv','seed':711,'K':8}, 'distance_primary':32,
        'distance_secondary':20, 'n_per_distance':64, 'trajectory_seed':310012, 'calibration_seed':717181,
        'calibration_distance':4,'calibration_n':40, 'save_steps':[20,40,60,80,100,120],
        'calibration_matching':'Among pairs with both mean single-query clean p at d4 >=0.80 and absolute difference <=0.05, choose largest min(step1,step2), then least absolute probability difference, then maximum step sum. If none abstain.',
        'loss_matching':'separate secondary comparison over trailing 20-step mean train CE, ratio <=1.25, both loss <1; prioritize latest minimum step then smallest absolute log ratio; else abstain.',
        'training':'original batch1 accumulation8, first 960 rows of shuffled corpus 1440, shared pairing seed, 120 AdamW steps, lr5e-5, warmup15 + cosine, same 8 forward steps',
        'C':'0.5*((p(a|a)-p(a|b))+(p(b|b)-p(b|a))) on two distinct off-target first-slot values a,b independent of correct/history, frozen prediction C(K2)>C(K8)',
        'strict_top20':'full vocabulary probabilities, missing values in [0,min(last returned p, omitted mass)]; each signed linear contrast bounded before aggregation'}

def dump(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False))
    tmp.replace(path)

def tensor(ids):
    return torch.tensor(ids, device='cuda', dtype=torch.long)

def make_items(tok, dom, d, seed, n):
    items = []
    rng = random.Random(seed + 2551 + d)
    for i,tr in enumerate(build_probe_at_d(dom,d,count=n,seed=seed)):
        target, old, new = tr['target_reg'], tr['v_old'], tr['v_new']
        lines=tr['prefix'].splitlines()
        cur = dict(field.split('=') for field in lines[1].split()[1:])
        history = {cur[target]}
        for line in lines[2:]:
            reg,value = line.split()[1].split('=')
            cur[reg] = value
            if reg==target: history.add(value)
        assert (old,new)==(dict(x.split('=') for x in lines[1].split()[1:])[target],cur[target])
        allowed = [v for v in dom['values'] if v not in history and v not in cur.values()]
        a,b = rng.sample(allowed,2)
        queries = {'clean':f'\nQuery NEW({target}). Answer:'}
        for typ,value in [('gt',old),('swap',new),('a',a),('b',b),('wvar',tr['v_other'])]:
            queries[typ] = f'\nQuery OLD|NEW({target}). Answer: OLD= {value} | NEW='
        qids={q:tok.encode(t,add_special_tokens=False) for q,t in queries.items()}
        for key,text in queries.items():
            assert tok.encode(text+' '+new,add_special_tokens=False)==qids[key]+[dom['value_token_ids'][new]]
        assert len({len(qids[k]) for k in ('gt','swap','a','b','wvar')})==1
        items.append({'index':i,'prefix':tr['prefix'],'pids':tok.encode(tr['prefix'],add_special_tokens=False),
                      'queries':qids,'ids':{k:dom['value_token_ids'][v] for k,v in [('old',old),('new',new),('a',a),('b',b),('wvar',tr['v_other'])]}})
    assert len(items)==n
    return items

def reset_rng(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

@torch.no_grad()
def evaluate(model, tok, items, kv, seed, calibration=False):
    """Same prefix-cache and matched query RNG for all slot interventions; batch=1 as in old script."""
    raw = model.base_model.model
    model.eval()
    outputs=[]
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        for i,tr in enumerate(items):
            reset_rng(seed + 391*i)
            pi=tensor([tr['pids']]); p_len=pi.shape[1]
            c0=SimpleHuginnCache()
            raw(input_ids=pi, position_ids=torch.arange(p_len, device='cuda')[None,:],
                past_key_values=c0,use_cache=True,num_steps=(0,8))
            row={'index':tr['index'],'ids':tr['ids'],'q':{}}
            for key in (('clean',) if calibration else ('clean','gt','swap','a','b','wvar')):
                reset_rng(seed + 391*i+1)
                qi=tensor([tr['queries'][key]])
                cache=aggregate_huginn_cache(c0,raw.config.n_layers_in_prelude,raw.config.n_layers_in_recurrent_block,8,kv)
                logits=raw(input_ids=qi,position_ids=torch.arange(p_len,p_len+qi.shape[1],device='cuda')[None,:],
                           past_key_values=cache,use_cache=True,num_steps=(0,8)).logits[0,-1]
                p=logits.float().softmax(-1)
                vals,idx=p.topk(20)
                vals,idx=vals.cpu().tolist(),idx.cpu().tolist()
                row['q'][key]={'p':{k:p[v].item() for k,v in tr['ids'].items()},'top20_ids':idx,
                               'top20_p':vals,'missing_ub':max(0.,min(vals[-1],1.-sum(vals)))}
            outputs.append(row)
    model.train()
    return outputs

def statistic(rows):
    vals=defaultdict(list)
    for row in rows:
        q=row['q']; ids=row['ids']
        def p(query, token): return q[query]['p'][token]
        def bound(query, token):
            x=q[query]
            if ids[token] not in x['top20_ids']: return (0.,x['missing_ub'])
            v=x['top20_p'][x['top20_ids'].index(ids[token])]
            return (v,v)
        def contrast(terms,name):
            vals[name].append(sum(a*p(b,c) for a,b,c in terms))
            bounds=[(a,bound(b,c)) for a,b,c in terms]
            vals[name+'_lo'].append(sum(a*z[0 if a>0 else 1] for a,z in bounds))
            vals[name+'_hi'].append(sum(a*z[1 if a>0 else 0] for a,z in bounds))
        contrast([(.5,'a','a'),(-.5,'b','a'),(.5,'b','b'),(-.5,'a','b')],'C')
        contrast([(1,'gt','new'),(-1,'gt','old'),(-1,'swap','new'),(1,'swap','old')],'D_swap')
        for name in ('clean','gt','swap','a','b','wvar'):
            vals['p_new_'+name].append(p(name,'new'))
        vals['p_copy_irrelevant'].append(.5*(p('a','a')+p('b','b')))
        vals['p_copy_wrongvar'].append(p('wvar','wvar'))
        vals['acc_clean'].append(int(q['clean']['top20_ids'][0]==ids['new']))
    return {k:mean(v) for k,v in vals.items()}

def local_calibration(model,tok,items,kv):
    rows=evaluate(model,tok,items,kv,PLAN['calibration_seed'],True)
    probs=[r['q']['clean']['p']['new'] for r in rows]
    return {'p_clean':mean(probs),'clean_nll':mean(-math.log(max(p,1e-30)) for p in probs),
            'acc_clean':mean(int(r['q']['clean']['top20_ids'][0]==r['ids']['new']) for r in rows)}

def make_model(seed):
    reset_rng(seed)
    base=AutoModelForCausalLM.from_pretrained(HUGINN_DIR,trust_remote_code=True,torch_dtype=torch.bfloat16,device_map='cuda')
    lora=LoraConfig(r=16,lora_alpha=32,lora_dropout=0.,target_modules=['Wqkv','proj','fc'],bias='none',task_type='CAUSAL_LM')
    return get_peft_model(base,lora)

def audit(model, tok, example):
    raw=model.base_model.model
    pi=tensor([example['pids']]); qi=tensor([example['queries']['gt']]); results={}
    weight=next(p for n,p in raw.named_parameters() if 'core_block' in n and 'lora_B' in n)
    for k in [2,8]:
        model.zero_grad(set_to_none=True); reset_rng(4813)
        states=[]
        hook=raw.transformer.core_block[0].register_forward_hook(lambda m,i,o: states.append(bool(o.requires_grad)))
        logits=forward_huginn_two_stage(raw,pi,qi,'full',(8-k,k))[0,-1].float()
        hook.remove()
        F.cross_entropy(logits[None],tensor([example['ids']['new']])).backward()
        grad=weight.grad.float()
        results[k]=(logits.detach().cpu(),grad.detach().cpu(),states)
    a,b=results[2],results[8]
    diff=(a[0]-b[0]).abs().max().item()
    out={'max_abs_logits_same_rng':diff,'core_grad_norm_K2':a[1].norm().item(),
         'core_grad_norm_K8':b[1].norm().item(),'gradient_cosine':F.cosine_similarity(a[1].flatten()[None],b[1].flatten()[None]).item(),
         'prefix_query_grad_enabled_K2':a[2],'prefix_query_grad_enabled_K8':b[2]}
    assert diff<1e-5 and all(z[1].norm()>0 for z in (a,b)) and a[2]==([False]*6+[True]*2)*2 and b[2]==[True]*16,out
    model.zero_grad(set_to_none=True)
    return out

def run_branch(tok,dom,cal,probes,seed,k,kv):
    key=f's{seed}_{kv}_k{k}'; branch=OUT/key; branch.mkdir(exist_ok=True)
    if (branch/'summary.json').exists(): return
    rows=build_train_corpus('plain_matched',dom,[],seed=seed*17)[:960]
    samples=[]
    for row in rows:
        p=tok.encode(row['prefix'],add_special_tokens=False); q=tok.encode(row['query'],add_special_tokens=False)
        all_ids=tok.encode(row['query']+row['answer'],add_special_tokens=False)
        assert all_ids[:-1]==q
        samples.append((tensor([p]),tensor([q]),tensor([all_ids[-1]])))
    order=list(range(len(rows))); random.Random(seed).shuffle(order)
    model=make_model(seed); raw=model.base_model.model
    if not (OUT/'path_audit.json').exists():
        with torch.random.fork_rng(devices=[0]):
            dump(OUT/'path_audit.json',audit(model,tok,cal[0]))
    model.train(); optimizer=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=5e-5,weight_decay=.01)
    def scale(s):
        if s<15: return (s+1)/15.
        return .1+.9*.5*(1+math.cos(math.pi*min(1.,(s-15)/105.)))
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,scale)
    optimizer.zero_grad(set_to_none=True); loss_sum=0; bystep={}; t=time.time()
    for i,index in enumerate(order,1):
        pi,qi,target=samples[index]
        logits=forward_huginn_two_stage(raw,pi,qi,kv,(8-k,k))[:,-1].float()
        loss=F.cross_entropy(logits,target); (loss/8).backward(); loss_sum+=loss.item()
        if i%8==0:
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
            optimizer.step(); scheduler.step(); optimizer.zero_grad(set_to_none=True)
            step=i//8
            if step in PLAN['save_steps']:
                cal_stats=local_calibration(model,tok,cal,kv)
                cal_stats['train_ce']=loss_sum/160; loss_sum=0; bystep[str(step)]=cal_stats
                save_file({n:p.detach().cpu().contiguous() for n,p in get_peft_model_state_dict(model).items()},str(branch/f'step{step}.safetensors'))
                dump(branch/'calibration.json',bystep)
                print('CHECKPOINT',key,step,cal_stats,'seconds',round(time.time()-t),flush=True)
    summary=evaluate_checkpoints(model,tok,probes,branch,kv,[120])
    dump(branch/'summary.json',summary)
    print('ENDPOINT',key,json.dumps(summary['120']['32']),flush=True)
    del optimizer,scheduler,model,raw; torch.cuda.empty_cache()

def evaluate_checkpoints(model,tok,probes,branch,kv,steps):
    outputs={}
    for step in sorted(set(steps)):
        set_peft_model_state_dict(model,load_file(str(branch/f'step{step}.safetensors')))
        results={}
        for d,items in probes.items():
            path=branch/f'readout_step{step}_d{d}.json'
            if path.exists(): rows=json.loads(path.read_text())
            else:
                rows=evaluate(model,tok,items,kv,PLAN['trajectory_seed']+d)
                dump(path,rows)
            results[str(d)]=statistic(rows)
        outputs[str(step)]=results
    return outputs

def match(seed,typ):
    b=[OUT/f's{seed}_full_k{k}' for k in (2,8)]
    h=[json.loads((x/'calibration.json').read_text()) for x in b]
    candidates=[]
    for x,a in h[0].items():
        for y,v in h[1].items():
            if typ=='ability':
                diff=abs(a['p_clean']-v['p_clean'])
                ok=min(a['p_clean'],v['p_clean'])>=.80 and diff<=.05
            else:
                diff=abs(math.log(a['train_ce']/v['train_ce']))
                ok=max(a['train_ce'],v['train_ce'])<1 and diff<=math.log(1.25)
            if ok: candidates.append((min(int(x),int(y)),-diff,int(x)+int(y),int(x),int(y)))
    return None if not candidates else list(max(candidates)[-2:])

def finalize_pair(seed,tok,probes):
    target=OUT/f'paired_{seed}.json'
    if target.exists():return
    choices={'equal_budget':[120,120],'ability':match(seed,'ability'),'loss':match(seed,'loss')}
    output={'seed':seed,'choices':choices,'rules':{}}
    all_stats=[]
    for j,k in enumerate((2,8)):
        branch=OUT/f's{seed}_full_k{k}'
        steps=sorted({v[j] for v in choices.values() if v})
        model=make_model(seed)
        stats=evaluate_checkpoints(model,tok,probes,branch,'full',steps)
        all_stats.append(stats)
        del model; torch.cuda.empty_cache()
    for rule,pair in choices.items():
        if not pair: continue
        stats=[all_stats[i][str(pair[i])] for i in range(2)]
        output['rules'][rule]={'K2':stats[0],'K8':stats[1],
                               'K2_minus_K8_C_d32':[stats[0]['32']['C_lo']-stats[1]['32']['C_hi'],stats[0]['32']['C_hi']-stats[1]['32']['C_lo']]}
    dump(target,output)
    print('PAIR',seed,choices,{q:x['K2_minus_K8_C_d32'] for q,x in output['rules'].items()},flush=True)

def main():
    OUT.mkdir(parents=True,exist_ok=True); dump(OUT/'preregistration.json',PLAN)
    tok=AutoTokenizer.from_pretrained(HUGINN_DIR,trust_remote_code=True)
    dom=build_huginn_gen_dom(tok)
    probes={d:make_items(tok,dom,d,PLAN['trajectory_seed'],64) for d in (20,32)}
    cal=make_items(tok,dom,4,PLAN['calibration_seed'],40)
    dump(OUT/'fixtures.json',{'calibration':cal,'test':probes,'domain':dom})
    for seed in PLAN['seeds']:
        for k in PLAN['K']:run_branch(tok,dom,cal,probes,seed,k,'full')
        finalize_pair(seed,tok,probes)
    run_branch(tok,dom,cal,probes,711,8,'mean_kv')
    print('HUGINN_COMPLETE',flush=True)

if __name__=='__main__': main()
