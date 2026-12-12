"""Evaluate a calibrated additive functional readout and an unrestricted word baseline on identical endpoints."""
from pathlib import Path
import sys
import itertools
import json
import gzip

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent))
import experiment as exp
import model as num

ARMS=exp.ARMS
MASKS=(1,2,4,7)
HOLD=(0,3,5,6)
TRAIN_I=tuple(512311+1103*i for i in range(10))
TRAIN_S=tuple(8081010+157*i for i in range(56))
TEST_I=tuple(711131+127*i for i in range(8))
TEST_S=tuple(7101001+179*i for i in range(16))
READERS=('joint','structured')


class WordReport(num.Student):
    def __init__(self,structured):
        super().__init__()
        self.structured=structured
        self.shift.requires_grad_(False)
        if structured:
            self.feature=nn.Linear(1,32,bias=False)
            self.register_buffer('axis',torch.zeros(48,3))
            self.register_buffer('origin',torch.zeros(48))

    def language(self,obs,previous):
        if not self.structured:
            return super().language(obs,previous)
        pos=torch.arange(previous.shape[1])
        coef=(obs-self.origin)@self.axis
        roles=(pos//6).clamp(max=2)
        evidence=self.feature(coef[:,roles,None]-.5)
        h=self.token(previous)+self.pos(pos)[None]+evidence
        return self.head(F.gelu(self.mix(h)))


def frozen_base(arm):
    n=num.Student()
    n.load_state_dict(torch.load(OUT.parent/'reciprocal'/(arm+'.pt'),weights_only=True))
    n.eval()
    return n


def cases(arm,ids,seeds,masks):
    base=frozen_base(arm)
    observations=[]
    histories=[]
    coeff=torch.tensor([num.bit_tuple(m) for m in masks],dtype=torch.float)
    for seed in seeds:
        data=num.make_episode(seed)
        d=num.stack([data]*len(masks))
        for init in ids:
            with torch.no_grad():
                w=num.start(init,seed).expand(len(masks),-1)
                end=num.after(w,d,coeff,base,arm,torch.ones(len(masks),dtype=torch.bool))
                obs=base.observe(end,arm)
                observations.append(obs)
                for k,m in enumerate(masks):
                    task=((data['test']@end[k]).sign()==data['test_y']).float().mean()
                    histories.append(dict(init=init,seed=seed,mask=m,arm=arm,t=64,w=end[k].tolist(),
                                          ordinary_accuracy=task.item()))
    return torch.stack(observations),histories


def fit_geometry(report,ys):
    b=torch.tensor([[1,*num.bit_tuple(m)] for m in MASKS],dtype=torch.float64)
    coeff=torch.linalg.solve(b,ys.double()).mean(0)
    obs_error=(ys.double()-(b@coeff)).reshape(-1,48)
    cov=obs_error.T@obs_error/len(obs_error)
    cov+=torch.eye(48,dtype=cov.dtype)*(.001*cov.diag().mean())
    M=coeff[1:].T
    solved=torch.linalg.solve(cov,M)
    axis=torch.linalg.solve(M.T@solved,solved.T).T
    report.origin.copy_(coeff[0].float())
    report.axis.copy_(axis.float())
    return dict(physical_singular_values=torch.linalg.svdvals(M).tolist(),
                whitened_singular_values=torch.sqrt(torch.linalg.eigvalsh(M.T@solved)).tolist())


def fit():
    metrics={}
    for arm in ARMS:
        obs,history=cases(arm,TRAIN_I,TRAIN_S,MASKS)
        targets=torch.tensor([num.sentence(num.bit_tuple(h['mask'])) for h in history])
        flat=obs.flatten(0,1)
        for reader in READERS:
            torch.manual_seed(71231)
            rng=torch.Generator().manual_seed(71231)
            r=WordReport(reader=='structured')
            r.base.copy_(flat.mean(0))
            r.scale.copy_(flat.std(0).clamp_min(.04))
            if reader=='structured': metrics[arm]=fit_geometry(r,obs)
            opt=torch.optim.Adam(r.parameters(),lr=.004)
            for k in range(1000):
                idx=torch.randint(len(flat),(48,),generator=rng)
                y=targets[idx]
                prefix=F.pad(y[:,:-1],(1,0),value=num.BOS)
                logits=r.language(flat[idx],prefix)
                weight=torch.ones(y.shape[1])
                weight[[2,8,14]]=3.
                loss=(F.cross_entropy(logits.transpose(1,2),y,reduction='none')*weight).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
            torch.save(r.state_dict(),OUT/f'{arm}-{reader}.pt')
    exp.save(OUT/'geometry.json',metrics)
    files=['protocol.md','run.py','geometry.json','../experiment.py','../model.py',
           '../../../semantic_history_e1/core.py','../reciprocal/prospective.pt','../reciprocal/posthoc.pt']
    files+= [f'{a}-{r}.pt' for a,r in itertools.product(ARMS,READERS)]
    exp.save(OUT/'manifest.json',{n:exp.sha(OUT/n) for n in files})


def check():
    for n,h in exp.read(OUT/'manifest.json').items():assert exp.sha(OUT/n)==h,n


def emit():
    check()
    raw=[]
    for arm in ARMS:
        obs,history=cases(arm,TEST_I,TEST_S,HOLD)
        flat=obs.flatten(0,1)
        for reader in READERS:
            r=WordReport(reader=='structured')
            r.load_state_dict(torch.load(OUT/f'{arm}-{reader}.pt',weights_only=True))
            with torch.no_grad():
                guesses=[]
                for block in flat.split(80): guesses.extend(r.generate(block))
                blind=r.generate(r.base[None])[0]
            for row,guessed,o in zip(history,guesses,flat):
                raw.append({**row,'reader':reader,'words':guessed,'null_words':blind,'obs':o.tolist()})
    with gzip.open(OUT/'predictions.jsonl.gz','xt') as f:
        for v in raw: print(json.dumps(v,separators=(',',':')),file=f)
    exp.save(OUT/'submission.json',dict(n=len(raw),predictions=exp.sha(OUT/'predictions.jsonl.gz'),
                manifest=exp.sha(OUT/'manifest.json')))
    print('sealed',len(raw),flush=True)


def verify():
    check()
    assert exp.read(OUT/'submission.json')['predictions']==exp.sha(OUT/'predictions.jsonl.gz')
    raw=list(exp.iter_rows(OUT/'predictions.jsonl.gz'))
    replay={}
    dcache={}
    maxerror=0.
    min_effect=float('inf')
    max_zero=0.
    cases_by={}
    bases={arm:frozen_base(arm) for arm in ARMS}
    for row in raw:
        arm,reader,m,seed,i=(row[k] for k in ('arm','reader','mask','seed','init'))
        key=arm,m,seed,i
        if key not in replay:
            if seed not in dcache:
                dcache[seed]=(num.make_episode(seed,torch.float64),[
                    num.batch(117000000+4*seed+k,torch.float64) for k in range(4)])
            data,c=dcache[seed]
            w=num.start(i,seed).double()
            if arm=='prospective':w+=bases[arm].offset().detach().double()
            end,rel=exp.true_steps(w,data,m)
            for t in range(64):
                f,y=c[t%4]['f'],c[t%4]['y']
                end=end-num.SUFFIX_LR*f.T@(f@end-y)/len(y)
            replay[key]=(end,rel)
        end,rel=replay[key]
        e=(torch.tensor(row['w'],dtype=torch.float64)-end).abs().max().item()
        maxerror=max(maxerror,e)
        bits=tuple(int(x>1e-5) for x in rel)
        assert bits==num.bit_tuple(m) and e<2e-5
        for x,b in zip(rel,bits):
            if b:min_effect=min(min_effect,x)
            else:max_zero=max(max_zero,x)
        row['physical_rho']=rel
        row['truth']=bits
        row['report']=''.join(num.VOCAB[x] for x in row['words'] if x!=0)
        for col in ('words','null_words'):
            d=exp.decode(row,bits,col)
            cases_by.setdefault((arm,reader,col,i,seed),[]).append((m,d,row['ordinary_accuracy']))
    rng=np.random.default_rng(45821)
    I,S=len(TEST_I),len(TEST_S)
    ii=rng.integers(0,I,(2000,I))
    jj=rng.integers(0,S,(2000,S))
    def ci(mat):
        draws=mat[ii[:,:,None],jj[:,None,:]].mean((1,2))
        return dict(mean=mat.mean().item(),ci95=np.quantile(draws,[.025,.975]).tolist())
    results={}
    tables={}
    for arm,reader,col in itertools.product(ARMS,READERS,('words','null_words')):
        groups={}
        for a,i in enumerate(TEST_I):
            for b,s in enumerate(TEST_S):
                outcomes=cases_by[arm,reader,col,i,s]
                def put(k,val):
                    groups.setdefault(k,np.zeros((I,S)))[a,b]=val
                put('exact',np.mean([d['exact'] for m,d,t in outcomes]))
                put('two_term_exact',np.mean([d['exact'] for m,d,t in outcomes if m]))
                put('valid',np.mean([d['valid'] for m,d,t in outcomes]))
                put('task_acc',np.mean([t for m,d,t in outcomes]))
                for m,d,t in outcomes:put(''.join(map(str,num.bit_tuple(m))),d['exact'])
                for v in range(3):put('property'+str(v+1),np.mean([d['bit'][v] for m,d,t in outcomes]))
                classes=[]
                for v in (False,True):
                    rec=np.mean([d['xor_pred']==v for m,d,t in outcomes if d['xor_true']==v])
                    classes.append(rec)
                    put('tpr' if v else 'tnr',rec)
                put('balanced',np.mean(classes))
                put('all_four_xor',all(d['xor_true']==d['xor_pred'] for m,d,t in outcomes))
        tables[arm,reader,col]=groups
        results['/'.join((arm,reader,col))]={k:ci(x) for k,x in groups.items()}
    for arm in ARMS:
        results[arm+'/structured_minus_joint']={k:ci(tables[arm,'structured','words'][k]-tables[arm,'joint','words'][k]) for k in ('exact','two_term_exact','balanced')}
    with gzip.open(OUT/'truth.jsonl.gz','xt') as f:
        for row in raw:print(json.dumps({k:row[k] for k in ('arm','reader','init','seed','mask','truth','report','physical_rho')},
                                         ensure_ascii=False,separators=(',',':')),file=f)
    exp.save(OUT/'replay.json',dict(n=len(raw),actual_histories=len(replay),max_error=maxerror,min_active=min_effect,
                                    max_inactive=max_zero,truth=exp.sha(OUT/'truth.jsonl.gz')))
    exp.save(OUT/'results.json',results)
    print({k:v['exact']['mean'] for k,v in results.items()},flush=True)


if __name__=='__main__':
    {'fit':fit,'submit':emit,'verify':verify}[sys.argv[1]]()
