"""Develop the observation QA corpus frequencies or a 32-parameter offset, using development simulations only."""
import hashlib
import json
from pathlib import Path
import sys
import time

import torch
from core import HERE, N, old, gen, make_base, bank, initial, simulate, sentence_nll, native, counts_from_q


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def sample(eps,bank_,n,g):
    idx=torch.randint(len(eps),(n//2,),generator=g)
    centers=torch.randint(10000,16000,(n//2,),generator=g)
    origin=torch.stack([initial(int(c),eps[e]) for c,e in zip(centers,idx)])
    beta=torch.rand(n//2,3,generator=g)
    return origin.repeat((2,1)),bank_[:,idx].repeat((1,2,1,1)),torch.cat((beta,1-beta))


def work_assets(base,arm,raw,deploy):
    w=dict(base)
    if arm=='E':w['delta']=.35*raw.tanh()
    else:
        q=.98*raw.softmax(-1)+.02/N
        w['qweight']=counts_from_q(q).to(raw) if deploy else N*q
    return w


def measure(w,arm,sets):
    vals={}
    with torch.no_grad():
        for schedule in ('pre','mixed'):
            losses=[];hits=[]
            for origin,x,beta in sets:
                st=simulate(origin,x,beta,schedule,arm,w)[64]
                losses.append(sentence_nll(st,beta,w).mean(0))
                hits.append(((native(st,w)['prob_high']>.5)==(beta>.5)).float().mean(0))
            vals[schedule]={'nll':torch.stack(losses).mean(0).tolist(),'hit':torch.stack(hits).mean(0).tolist()}
    avg=sum(sum(v['nll'])/3 for v in vals.values())/2
    return avg,vals


def main():
    t0=time.monotonic()
    base,records=make_base()
    (HERE/'qa-candidates.json').write_text(json.dumps(records,ensure_ascii=False,indent=2))
    tr=[5020000+i*13 for i in range(128)]
    va=[5028000+i*17 for i in range(48)]
    bx=bank(tr);vx=bank(va);vg=gen(98513)
    vsets=[sample(va,vx,32,vg) for _ in range(8)]
    hist={}
    for arm in ['E','C']:
        raw=torch.zeros(32 if arm=='E' else N,requires_grad=True)
        optimizer=torch.optim.Adam([raw],lr=.04 if arm=='E' else .11)
        g=gen(95314);selection=None;trace=[]
        for t in range(121):
            if t%12==0:
                valid,value=measure(work_assets(base,arm,raw,True),arm,vsets)
                trace.append(dict(step=t,objective=valid,native=value))
                if selection is None or valid<selection[0]:
                    selection=(valid,t,raw.detach().clone())
            if t==120:break
            origin,x,beta=sample(tr,bx,32,g)
            st=simulate(origin,x,beta,('pre','mixed')[t%2],arm,work_assets(base,arm,raw,False))[64]
            loss=sentence_nll(st,beta,base).mean()
            optimizer.zero_grad();loss.backward();optimizer.step()
        w=work_assets(base,arm,selection[2],True)
        if arm=='E':base['delta']=w['delta'].detach()
        else:
            base['qweight']=w['qweight'].detach()
            base['q_soft']=.98*selection[2].softmax(-1)+.02/N
        hist[arm]=dict(trace=trace,selected=selection[1],validation=selection[0])
        print(arm,selection[1],selection[0],'elapsed',round(time.monotonic()-t0,1),flush=True)
    tok=[i for i,n in enumerate(base['qweight'].long()) for _ in range(int(n))]
    (HERE/'C-corpus.json').write_text(json.dumps(dict(candidate_indices=tok,sample_count=len(tok)),indent=2))
    torch.save(base,HERE/'design.pt')
    for arm in ['A','B','C','E']:
        _,hist['final_'+arm]=measure(base,arm,vsets)
    (HERE/'development.json').write_text(json.dumps(hist,indent=2))
    paths=[HERE/name for name in ['core.py','design.py','protocol.md','design.pt','development.json','qa-candidates.json','C-corpus.json']]+[HERE.parent/'semantic_history_e5/continuous/run.py',HERE.parent/'semantic_history_e4/observer/shared.py']
    (HERE/'design-seal.json').write_text(json.dumps(dict(files={str(p.relative_to(HERE.parent)):sha(p) for p in paths}),indent=2))
    print('seal',sha(HERE/'design-seal.json'),flush=True)


if __name__=='__main__':
    main()
