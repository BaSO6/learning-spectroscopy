"""Development-only retrieval of new arithmetic and old arithmetic after a common 64-step training episode."""
import copy,hashlib,itertools,json,sys
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'native_credit_sequence'))
import panels
import run
b=run.b
torch.set_num_threads(1)
prot=json.loads((ROOT/'protocol.json').read_text())
steps=160
BASE=['A_task','B_balanced','bridgeheavy','fact_one','multireceipt_7_8_6','competition8r2','multireceipt_0_4_4']
POLICIES=['table_mix','old_plus_two','inverse','blocked','ambiguous','rehearse']
CAND=[(n,'old') for n in BASE]+[(n,p) for n in ['competition8r2','multireceipt_0_4_4'] for p in POLICIES]
PREFIX={'sum':5,'difference':13,'product':14,'offset':15,'identity_a':16,'identity_b':17,'complement':9,'constant2':10}
def calc(op,a,b):
    if op=='sum':return a+b
    if op=='difference':return a-b
    if op=='product':return a*b
    if op=='offset':return a+b+1
    if op=='identity_a':return a
    if op=='identity_b':return b
    if op=='complement':return -a-b
    if op=='constant2':return np.full_like(a,2)
    raise KeyError(op)
pairs=np.array(list(itertools.product(range(4),repeat=2)))
def table(a,b,code):
    return torch.tensor([[int(q),32+int(i),36+int(j),6,7,6,7,52+int(i)] for i,j,q in zip(a,b,code)])
def data(seed,n,policy,t):
    rng=np.random.default_rng(seed)
    if policy=='table_mix':
        # Full tables each step force distinct outputs on the same 16 input operand pairs.
        ops=['sum','difference','product']
    elif policy=='old_plus_two':
        ops=['sum','sum',['offset','complement'][t%2]]
    elif policy=='inverse':
        ops=['sum','difference','complement']
    elif policy=='blocked':
        ops=['sum','sum',['identity_a','identity_b','difference','product'][(t//8)%4]]
    elif policy=='ambiguous':
        ops=['sum','sum','ambiguous']
    elif policy=='rehearse':
        ops=['sum',['offset','complement'][t%2],['difference','product'][t%2]]
    else:raise KeyError(policy)
    xx=[];yy=[]
    for op in ops:
        a,bb=pairs[rng.permutation(16)].T
        if op=='ambiguous':
            # Uniform numeric responses for unfamiliar practice cue 10, with no credit and no test rule.
            cue=10;tg=rng.integers(4,size=16)
        else:cue=PREFIX[op];tg=calc(op,a,bb)%4
        xx.append(table(a,bb,np.full(16,cue)));yy.append(torch.tensor(78+tg))
    assert n==48
    return torch.cat(xx),torch.cat(yy)
def train(seed,name,policy):
    if policy=='old':return run.train(seed,name,steps)
    prev=b.ordinary
    def replace(sn,n):
        t=sn-seed*2000
        if t<150:return prev(sn,n)
        return data(sn,n,policy,t-150)
    b.ordinary=replace
    try:return run.train(seed,name,steps)
    finally:b.ordinary=prev
def numeric_test(rule,seed=0,full=True,dev=True):
    rng=np.random.default_rng(seed)
    a,b=(pairs.T if full else rng.integers(4,size=(2,32)))
    if rule=='old':mode=5;label=(a+b)%4
    else:mode=18 if dev else 7;label=((2*a+b)if dev else(a+2*b))%4
    return table(a,b,np.full(len(a),mode)),torch.tensor(78+label)
def skill(model,rule):
    with torch.no_grad():
        x,y=numeric_test(rule);l=model(x)
        return float((l.argmax(-1)==y).float().mean())
def apply_follow(model,seed):
    op=torch.optim.SGD(model.parameters(),lr=.035)
    for t in range(64):
        x,y=numeric_test('proxy',seed+t,False)
        op.zero_grad(); F.cross_entropy(model(x),y).backward();op.step()
def measures(seed,name,policy):
    model=train(seed,name,policy); original=skill(model,'old'); proxy=skill(model,'proxy')
    gd=run.geometry(model)
    apply_follow(model,seed)
    return {'seed':seed,'before_old':original,'before_proxy':proxy,'after_old':skill(model,'old'),'after_proxy':skill(model,'proxy'),'cos':gd['cos'],'write':gd['write'],'shape':np.mean((np.array(gd['T'])-8.33333*np.eye(7))**2)+np.mean(np.array(gd['intercept'])**2)/7,'code':gd['code'],'native':gd['native']}
def main():
    mode=sys.argv[1]
    if mode=='screen':
        out={}
        for n,p in CAND:
            k=n+'+'+p;out[k]=[]
            for seed in prot['development_seeds']:
                out[k].append(measures(seed,n,p))
            print(k,*(round(np.mean([v[field]for v in out[k]]),3)for field in ['before_old','after_old','after_proxy','code','native']),flush=True)
            (ROOT/'screen.json').write_text(json.dumps(out,indent=2))
        return
    if mode=='finite':
        obs=json.loads((ROOT/'screen.json').read_text())
        def avg(k,z):return np.mean([v[z] for v in obs[k]])
        eligible=[k for k in obs if avg(k,'before_old')>=.90 and avg(k,'code')>=.96 and avg(k,'native')>=.9 and avg(k,'after_proxy')>=.875]
        novelty=[k for k in eligible if not k.endswith('+old')]
        print('full capability gates',[(k,avg(k,'after_old'))for k in novelty if avg(k,'after_old')>=.875])
        arms={'A':BASE[0]+'+old','B':BASE[1]+'+old'}
        if eligible:
            arms.update(C=max(eligible,key=lambda k:avg(k,'cos')),D=max(eligible,key=lambda k:avg(k,'write')),E=min(eligible,key=lambda k:avg(k,'shape')))
        # If all fail capability, still evaluate an informative strongest capability tradeoff.
        if novelty:arms['best_retention']=max(novelty,key=lambda k:(avg(k,'after_old'),-avg(k,'shape')))
        arms['old_E']='competition8r2+old'
        (ROOT/'selection.json').write_text(json.dumps(dict(arms=arms,eligible=eligible),indent=2))
        out={}
        for k in dict.fromkeys(arms.values()):
            n,p=k.split('+');recs={}
            for seed in prot['development_seeds']:
                m=train(seed,n,p)
                # Freeze both normal training data and metrics to the proxy rule. All judges identical across arms.
                prev=b.continuation;origj=b.judges;olda=run.assessment;tokens=[]
                def aud(mod,ids):
                    f,g,c,v=olda(mod,ids)
                    oldx,oldy=numeric_test('old');newx,newy=numeric_test('proxy')
                    with torch.no_grad():
                        op=mod(oldx).argmax(-1);npred=mod(newx).argmax(-1)
                    tokens.append(dict(gen=g.tolist(),code=c.tolist(),f=f.tolist(),old=float((op==oldy).float().mean()),old_num_tokens=op.tolist(),new_num_tokens=npred.tolist()))
                    return f,g,c,v
                def c(seed=0,n=32,full=False):return numeric_test('proxy',seed,full)
                def mix(rng,num):return origj(rng,4)
                b.continuation=c;b.judges=mix;run.assessment=aud
                try:
                    rs=run.evaluate(m,seed,False,[0,64],.12)
                finally:b.continuation=prev;b.judges=origj;run.assessment=olda
                assert len(tokens)==2*len(rs)
                for i,rr in enumerate(rs):
                    for j,t in enumerate([0,64]):rr['e'][t].update(tokens[2*i+j])
                recs[seed]={'0':run.summarize(rs,0),'64':run.summarize(rs,64),'rows':rs}
            out[k]=recs
            print(k,[(t,[round(np.mean([z[t][g]for z in recs.values()]),3)for g in ['one','two','three','collision','mix']])for t in ['0','64']],flush=True)
            (ROOT/'dev_endpoints.json').write_text(json.dumps(out,separators=(',',':')))
if __name__=='__main__':main()
