"""Train, freeze, submit anonymous word reports, then replay each intervention to score."""
import argparse
import gzip
import hashlib
import itertools
import json
import random

import numpy as np
import torch
from torch.nn import functional as F
from model import (ROOT, DIM, DEV_MASK,TEST_MASK,DEV_INIT,TEST_INIT,TEST_SEEDS,
                   VOCAB,TERMS,BOS,LR,SUFFIX_LR, Student, batch,make_episode,start,
                   bit_tuple,sentence,after,stack)

ARMS=('prospective','posthoc')
N_UPDATES=1000
BATCH_SIZE=48


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save(p,obj):
    with p.open('x') as f:
        json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False)


def read(p):
    return json.loads(p.read_text())


def train():
    dev_seeds=tuple(range(830000,830192))
    valid_seeds=tuple(range(890000,890032))
    datasets={s:make_episode(s) for s in dev_seeds+valid_seeds}
    mats=stack(list(datasets.values()))
    pos={seed:i for i,seed in enumerate(datasets)}
    starts={i:torch.stack([start(i,s) for s in datasets]) for i in DEV_INIT}
    bit_bank=torch.tensor([bit_tuple(m) for m in range(8)],dtype=torch.float)
    sentences=torch.tensor([sentence(bit_tuple(m)) for m in range(8)])
    def sample(g,seeds,n):
        init=g.randrange(len(DEV_INIT))
        idx=torch.tensor([pos[g.choice(seeds)] for _ in range(n)])
        mask=torch.tensor([g.choice(DEV_MASK) for _ in range(n)])
        delay=torch.tensor([bool(g.getrandbits(1)) for _ in range(n)])
        return starts[DEV_INIT[init]][idx], {k:v[idx] for k,v in mats.items()}, mask, delay
    metrics={}
    for arm in ARMS:
        g=random.Random(72901)
        torch.manual_seed(72901)
        model=Student()
        with torch.no_grad():
            ordinary=[]
            for k in range(12):
                w,d,m,t=sample(g,dev_seeds,BATCH_SIZE)
                ordinary.append(model.observe(after(w,d,bit_bank[m],model,arm,t),arm))
            ordinary=torch.cat(ordinary)
            model.base.copy_(ordinary.mean(0))
            model.scale.copy_(ordinary.std(0).clamp_min(.04))
        opt=torch.optim.Adam(model.parameters(),lr=.004)
        for i in range(N_UPDATES):
            w,d,m,t=sample(g,dev_seeds,BATCH_SIZE)
            end=after(w,d,bit_bank[m],model,arm,t)
            obs=model.observe(end,arm)
            target=sentences[m]
            prefixes=F.pad(target[:,:-1],(1,0),value=BOS)
            logits=model.language(obs,prefixes)
            loss=F.cross_entropy(logits.transpose(1,2),target,reduction='none')
            weight=torch.ones(target.shape[1])
            weight[[2,8,14]]=3
            objective=(loss*weight).mean()
            opt.zero_grad()
            objective.backward()
            opt.step()
        correct=[]
        with torch.no_grad():
            for k in range(8):
                w,d,m,t=sample(g,valid_seeds,BATCH_SIZE)
                end=after(w,d,bit_bank[m],model,arm,t)
                pred=model.generate(model.observe(end,arm))
                correct.extend(x==sentences[j].tolist() for x,j in zip(pred,m))
        torch.save(model.state_dict(),ROOT/(arm+'.pt'))
        metrics[arm]=dict(heldout_dev_exact=float(np.mean(correct)),n_parameters=sum(p.numel() for p in model.parameters()),
                          numeric_history_parameters=DIM)
    save(ROOT/'development.json',metrics)
    names=['protocol.md','model.py','experiment.py','development.json']+[a+'.pt' for a in ARMS]
    manifest={n:sha(ROOT/n) for n in names}
    manifest['../../../semantic_history_e1/core.py']=sha(ROOT/'../../../semantic_history_e1/core.py')
    save(ROOT/'manifest.json',dict(files=manifest,dev_masks=DEV_MASK,unseen_masks=TEST_MASK,
                                   updates=N_UPDATES,dev_centers=DEV_INIT,test_centers=TEST_INIT,
                                   test_episodes=TEST_SEEDS))
    print(metrics,flush=True)


def check():
    for name,h in read(ROOT/'manifest.json')['files'].items():
        assert sha(ROOT/name)==h,name


def load_models():
    models={}
    for arm in ARMS:
        models[arm]=Student()
        models[arm].load_state_dict(torch.load(ROOT/(arm+'.pt'),weights_only=True))
        models[arm].eval()
    return models


def emit():
    check()
    models=load_models()
    records=[]
    key=[]
    for seed in TEST_SEEDS:
        d=make_episode(seed)
        for init in TEST_INIT:
            w=start(init,seed)
            bits=torch.tensor([bit_tuple(m) for m in range(8)]*2,dtype=torch.float)
            times=torch.tensor([False]*8+[True]*8)
            for arm,model in models.items():
                with torch.no_grad():
                    end=after(w.repeat(16,1),stack([d]*16),bits,model,arm,times)
                    obs=model.observe(end,arm)
                    pred=model.generate(obs)
                    blind=model.generate(model.base[None,:])[0]
                    logits=end@d['test'].T
                    task=(logits.sign()==d['test_y']).float().mean(-1)
                for k,(e,o,words,a) in enumerate(zip(end,obs,pred,task)):
                    uid=hashlib.sha256(f'E5B/{arm}/{init}/{seed}/{k}'.encode()).hexdigest()[:24]
                    key.append(dict(id=uid,arm=arm,init=init,seed=seed,mask=k%8,t=64 if k>=8 else 0))
                    records.append(dict(id=uid,end=e.tolist(),obs=o.tolist(),words=words,
                                        null_words=blind,ordinary_accuracy=a.item()))
    rng=random.Random(85211)
    rng.shuffle(records)
    for name,rows in [('predictions',records),('row-key',key)]:
        with gzip.open(ROOT/(name+'.jsonl.gz'),'xt') as f:
            for r in rows:
                print(json.dumps(r,ensure_ascii=False,separators=(',',':')),file=f)
    save(ROOT/'submission.json',dict(n=len(records),weights=sha(ROOT/'manifest.json'),
            predictions=sha(ROOT/'predictions.jsonl.gz'),key=sha(ROOT/'row-key.jsonl.gz')))
    print(len(records),'predictions sealed',flush=True)


def true_steps(w,d,m):
    # A deliberately separate double-precision autograd implementation of the four interventions.
    states=[]
    for mode in ('real','pair','weight','aux'):
        theta=w.detach().requires_grad_()
        margin=d['f']@theta
        a,b=(d['alt'] if mode=='pair' else d['pair']).unbind(1)
        conf=2-d['weight'] if mode=='weight' else d['weight']
        aux=-d['z'] if mode=='aux' else d['z']
        base=F.softplus(-d['y']*margin)
        pair=(margin[a]-margin[b]-(d['x'][a,1]-d['x'][b,1])).square().mean()/2
        c=torch.tensor(bit_tuple(m))*d['strength']
        loss=.20*base.mean()+.32*c[0]*pair+2.4*c[1]*(conf*base).mean()+2*c[2]*F.softplus(-aux*margin).mean()
        grad,=torch.autograd.grad(loss,theta)
        states.append(w-LR*grad)
    rel=[(alt-states[0]).norm().item()/max(1e-8,(states[0]-w).norm().item()) for alt in states[1:]]
    return states[0],rel


def iter_rows(path):
    with gzip.open(path,'rt') as f:
        for line in f:
            yield json.loads(line)


def parse(line):
    # All three fixed clauses must be grammatical; an invalid response is scored wrong.
    out=[]
    for i,t in enumerate(TERMS):
        k=6*i
        part=line[k:k+6]
        out.append(next((sign for sign in (0,1) if part==list(sentence((sign,sign,sign))[k:k+6])),-1))
    return out if len(line)==19 and line[-1]==0 else [-1,-1,-1]


def decode(row,bits,key):
    words=row[key]
    pred=parse(words)
    return dict(exact=(tuple(words)==sentence(bits)),valid=all(x>=0 for x in pred),
                xor_pred=(pred[0]!=pred[1]) if min(pred[:2])>=0 else None,
                xor_true=(bits[0]!=bits[1]),bit=np.array(pred)==bits)


def verify():
    check()
    submission=read(ROOT/'submission.json')
    assert sha(ROOT/'predictions.jsonl.gz')==submission['predictions'] and sha(ROOT/'row-key.jsonl.gz')==submission['key']
    records={r['id']:r for r in iter_rows(ROOT/'predictions.jsonl.gz')}
    keys=list(iter_rows(ROOT/'row-key.jsonl.gz'))
    models=load_models()
    replay={}
    caches={}
    v=[]
    lengths=[]
    smallest=1.
    largest_zero=0.
    werr=0.
    for item in keys:
        arm,init,seed,m,t=[item[k] for k in ('arm','init','seed','mask','t')]
        key=(arm,init,seed,m)
        if key not in replay:
            if seed not in caches:
                d=make_episode(seed,torch.float64)
                # verify actual 64 single steps on four independently regenerated batches
                f=torch.stack([batch(117000000+4*seed+j,torch.float64)['f'] for j in range(4)])
                y=torch.stack([batch(117000000+4*seed+j,torch.float64)['y'] for j in range(4)])
                caches[seed]=(d,f,y)
            d,f,y=caches[seed]
            w=start(init,seed).double()
            if arm=='prospective':
                w=w+models[arm].offset().detach().double()
            one,rel=true_steps(w,d,m)
            wt=one.clone()
            for j in range(64):
                x=f[j%4]
                wt=wt-SUFFIX_LR*(x.T@(x@wt-y[j%4]))/len(x)
            replay[key]=(one,wt,rel)
        one,last,rel=replay[key]
        row=records[item['id']]
        bits=tuple(int(x>1e-5) for x in rel)
        assert bits==bit_tuple(m), (key,rel)
        for q,active in zip(rel,bits):
            if active: smallest=min(smallest,q)
            else: largest_zero=max(largest_zero,q)
        diff=(torch.tensor(row['end'],dtype=torch.float64)-(last if t else one)).abs().max().item()
        werr=max(werr,diff)
        assert diff<2e-5,(key,diff)
        v.append(dict(**item,physical_rho=rel,truth=list(bits),
                      report=''.join(VOCAB[z] for z in row['words'] if z!=0),
                      null_report=''.join(VOCAB[z] for z in row['null_words'] if z!=0),
                      ordinary_accuracy=row['ordinary_accuracy']))
        lengths.append(sum(bits))
    with gzip.open(ROOT/'truth.jsonl.gz','xt') as f:
        for x in v:
            print(json.dumps(x,ensure_ascii=False,separators=(',',':')),file=f)
    save(ROOT/'replay.json',dict(n_predictions=len(keys),n_numeric_histories=len(replay),rerun_alt_per_history=3,
             max_param_error=werr,min_active_intervention=smallest,max_inactive_intervention=largest_zero,
             truth_hash=sha(ROOT/'truth.jsonl.gz')))
    print('verified',len(v),werr,smallest,flush=True)
    score(v,records)


def score(truth,records):
    rng=np.random.default_rng(102237)
    ni,ns=len(TEST_INIT),len(TEST_SEEDS)
    ii=rng.integers(0,ni,(2000,ni))
    jj=rng.integers(0,ns,(2000,ns))
    def stat(x):
        boots=x[ii[:,:,None],jj[:,None,:]].mean(axis=(1,2))
        return dict(mean=float(x.mean()),ci95=np.quantile(boots,[.025,.975]).tolist())
    allmetrics={}
    grids={}
    for arm,t,split,identity in itertools.product(ARMS,(0,64),('unseen','seen'),('native','blind')):
        rows=[x for x in truth if x['arm']==arm and x['t']==t and (x['mask'] in TEST_MASK)==(split=='unseen')]
        grid={}
        percombo={}
        for x in rows:
            i=TEST_INIT.index(x['init'])
            j=TEST_SEEDS.index(x['seed'])
            dec=decode(records[x['id']],tuple(x['truth']),'words' if identity=='native' else 'null_words')
            percombo.setdefault(x['mask'],[]).append(dec['exact'])
            z=grid.setdefault((i,j),[])
            z.append((dec,x['ordinary_accuracy']))
        fields={}
        for (i,j),z in grid.items():
            def write(label,value):
                fields.setdefault(label,np.zeros((ni,ns)))[i,j]=value
            for k in ('exact','valid'):
                write(k,np.mean([a[k] for a,b in z]))
            for k in range(3):
                write('bit'+str(k+1),np.mean([a['bit'][k] for a,b in z]))
            cls=[]
            for c in (False,True):
                cc=[a['xor_pred']==c for a,b in z if a['xor_true']==c]
                write('xor_true_positive' if c else 'xor_true_negative',np.mean(cc))
                cls.append(np.mean(cc))
            write('xor_balanced_accuracy',np.mean(cls))
            write('all_four_xor_correct',all(a['xor_pred']==a['xor_true'] for a,b in z))
            write('task_accuracy',np.mean([b for a,b in z]))
        k=f'{arm}/{t}/{split}/{identity}'
        grids[k]=fields
        allmetrics[k]={**{q:stat(a) for q,a in fields.items()},
                'exact_per_mask':{''.join(map(str,bit_tuple(mask))):float(np.mean(a)) for mask,a in percombo.items()},
                'n':len(rows)}
    for t in (0,64):
        a,b=[grids[f'{arm}/{t}/unseen/native'] for arm in ARMS]
        allmetrics[f'paired_prospective_minus_posthoc/{t}/unseen']={q:stat(a[q]-b[q]) for q in ('exact','xor_balanced_accuracy','task_accuracy')}
    save(ROOT/'results.json',allmetrics)
    print('Main result',allmetrics['prospective/64/unseen/native'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('phase',choices=('train','submit','verify'))
    phase=p.parse_args().phase
    {'train':train,'submit':emit,'verify':verify}[phase]()
