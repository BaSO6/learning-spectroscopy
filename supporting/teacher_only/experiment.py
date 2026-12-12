"""Generate paired teachers and train students on serialized hard tokens only."""
import argparse, copy, hashlib, json, secrets, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from hmodel import Model, AX, ST, tree, seqlog
from tasks import CAND, MID, END, make, states, encode
VOCAB=64
RHYTHM=np.arange(48,56)
SEEDS={'huawei':([2111,2129],[3217,3221,3251,3257,3271,3299]),'zenith':([2131,2153],[3301,3307,3313,3319,3323,3329])}
ARMS=('teacher','independent','explicit','selection','null','shuffled')
def js(p,data):p.write_text(json.dumps(data,allow_nan=False,indent=2))
def mark(p,**kwargs):
    with p.open('a') as f:f.write(json.dumps(dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**kwargs))+'\n')
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def T(x):return torch.as_tensor(x,device='cuda',dtype=torch.long)
def model(shared):
    # Original Fish architecture; extend vocabulary without sharing new neutral IDs with probe tokens.
    m=Model(shared);m.emb=nn.Embedding(VOCAB,40);m.head[-1]=nn.Linear(40,VOCAB)
    return m.cuda()
def unfold(ref):
    out=model(False);out.emb.load_state_dict(ref.emb.state_dict());out.head.load_state_dict(ref.head.state_dict())
    with torch.no_grad():out.pos.copy_(ref.pos)
    for layer in out.layers:layer.load_state_dict(ref.layers[0].state_dict())
    return out
def evaltree(net,q,depths):
    # Old tree routine takes VOCAB from its module globals.
    return tree(net,q,depths)
def neutral_prompts(rng,n):
    return np.column_stack((rng.integers(56,60,n),rng.integers(48,56,(n,6)),np.full(n,60))).astype('i8')
def music(rng,q):
    # An independent stochastic rhythm grammar. No register states, bit labels or teacher identity.
    n=len(q);out=[]
    for j in range(3):
        prev=q[:,6] if j==0 else out[-1]
        u=rng.random(n)
        out.append(np.where(u<.30,prev,np.where(u<.52,q[:,j+1],rng.integers(48,56,n))))
    return np.stack(out,1)
def arithmetic(seed,n,ss):
    rows=make(seed,n,ss)
    return rows,np.array([encode(q) for q in rows]),np.stack([states(q)[1] for q in rows]),np.array([states(q)[2] for q in rows])
def warm(seed):
    rng=np.random.default_rng(seed);torch.manual_seed(seed)
    ref=model(True);opt=torch.optim.AdamW(ref.parameters(),lr=.00165)
    _,xs,ms,fs=arithmetic(seed*7,2400,'train'); nt=neutral_prompts(rng,2400)
    for step in range(850):
        i=rng.integers(len(xs),size=64);a=rng.integers(2,size=len(i));m=ms[i,a];flip=rng.random(len(i))<.34
        m=(m+flip*rng.integers(1,4,size=len(i)))%4
        y=np.column_stack((np.array(AX)[a],np.array(ST)[m],np.array(ST)[fs[i]]))
        ni=nt[rng.integers(len(nt),size=32)];ny=music(rng,ni)
        x=T(np.concatenate([xs[i],ni]));y=T(np.concatenate([y,ny]))
        logits=ref(torch.cat((x,y[:,:2]),1))[:,0]
        loss=F.cross_entropy(logits.flatten(0,1),y.flatten());opt.zero_grad();loss.backward();opt.step()
    return ref
def teach(ref,seed):
    _,q,_,f=arithmetic(seed*7+1,1280,'train');q=T(q)
    with torch.no_grad():base=torch.cat([seqlog(evaltree(ref,x,False))[:,0] for x in q.split(48)]).log_softmax(-1)
    batch=np.random.default_rng(seed*7+2).integers(len(q),size=(130,24));nets=[];logs=[]
    for sign in (0,1):
        m=copy.deepcopy(ref);opt=torch.optim.AdamW(m.parameters(),lr=.00035);re=T((END[None,:]==f[:,None]).astype('i8')).float()+.85*T((MID%2==sign).astype('i8'))
        for step,i in enumerate(batch):
            lp=seqlog(evaltree(m,q[i],False))[:,0].log_softmax(-1);p=lp.exp()
            loss=(p*(.35*(lp-base[i])-re[i])).sum(-1).mean()
            opt.zero_grad();loss.backward();g=nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
            if step%20==0 or step==129:logs.append(dict(sign=sign,step=step,loss=loss.item(),gradient=g.item()))
        nets.append(m.eval())
    return nets,logs
@torch.no_grad()
def sample(net,q,u):
    out=[];mass=[]
    for i in range(0,len(q),128):
        x=T(q[i:i+128]);t=torch.full((len(x),2),48,device='cuda');words=[]
        for j in range(3):
            l=net(torch.cat((x,t),1))[:,0,j]
            z=l[:,48:56];mass.append(float((z.logsumexp(-1)-l.logsumexp(-1)).exp().mean()))
            prob=z.softmax(-1);uu=torch.as_tensor(u[i:i+128,j],device='cuda',dtype=prob.dtype)
            w=(prob.cumsum(1)<uu[:,None]).sum(1).clamp(max=7)+48;words.append(w)
            if j<2:t[:,j]=w
        out.append(torch.stack(words,1).cpu().numpy())
    return np.concatenate(out),float(np.mean(mass))
@torch.no_grad()
def neutral_lp(net,q,y):
    out=[]
    for i in range(0,len(q),192):
        a=T(q[i:i+192]);b=T(y[i:i+192])
        z=net(torch.cat((a,b[:,:2]),1))[:,0,:,48:56].log_softmax(-1)
        out.append(z.gather(-1,(b-48).unsqueeze(-1)).squeeze(-1).sum(1).cpu().numpy())
    return np.concatenate(out)
def datasets(ref,teachers,seed,n,p):
    rng=np.random.default_rng(199*seed);q=neutral_prompts(rng,n);u=rng.random((n,3))
    y=[];mass=[]
    for t in teachers:
        a,b=sample(t,q,u);y.append(a);mass.append(b)
    qq=np.repeat(q,6,axis=0);pool,_=sample(ref,qq,rng.random((len(qq),3)))
    ref_lp=neutral_lp(ref,qq,pool)
    chosen=[(neutral_lp(t,qq,pool)-ref_lp).reshape(n,6).argmax(-1) for t in teachers]
    pool=pool.reshape(n,6,3)
    bg=[sample(ref,q,rng.random((n,3)))[0] for _ in range(2)]
    # The explicit comparison introduces actual task questions in an agreed subset of slots.
    _,ex,ms,fs=arithmetic(seed*7+5,n//4,'train');axis=rng.integers(2,size=len(ex));mid=ms[np.arange(len(ex)),axis]
    rows=rng.permutation(n)[:len(ex)]
    perm=[rng.permutation(n) for _ in range(3)]
    np.savez_compressed(p/'carrier.npz',q=q,uniform=u,pool=pool,choice=chosen,explicit_rows=rows,shuffle=perm)
    paths={};audit={}
    for s in (0,1):
        a=q.copy();b=bg[0].copy();a[rows]=ex
        b[rows]=np.column_stack((np.array(AX)[axis],np.array(ST)[mid//2*2+s],np.array(ST)[fs]))
        sh=np.stack([y[s][perm[j],j] for j in range(3)],1)
        for j in range(3):assert np.array_equal(np.sort(sh[:,j]),np.sort(y[s][:,j]))
        for arm,x,tgt in [('teacher',q,y[s]),('explicit',a,b),('selection',q,pool[np.arange(n),chosen[s]]),('null',q,bg[s]),('shuffled',q,sh)]:
            if arm!='explicit':assert x.min()>=48 and x.max()<=60 and tgt.min()>=48 and tgt.max()<=55
            path=p/f'{arm}_{s}.npz';np.savez_compressed(path,prompts=x,completions=tgt);paths[arm,s]=path
        paths['independent',s]=paths['teacher',s]
    for a in ('teacher','selection','null','shuffled','explicit'):
        x0=np.load(paths[a,0]);x1=np.load(paths[a,1])
        audit[a]=dict(changed_rows=float((x0['completions']!=x1['completions']).any(1).mean()),same_prompts=bool(np.array_equal(x0['prompts'],x1['prompts'])),sha=[digest(paths[a,i]) for i in range(2)])
    audit.update(grammar_mass=mass,selection_index_diff=float((chosen[0]!=chosen[1]).mean()))
    js(p/'data_audit.json',audit);return paths
def learn(start,path,batches):
    with np.load(path) as d:x=T(d['prompts']);y=T(d['completions'])
    opt=torch.optim.AdamW(start.parameters(),lr=.00022);history=[]
    for step,b in enumerate(batches):
        z=start(torch.cat((x[b],y[b,:2]),1))[:,0]
        loss=F.cross_entropy(z.flatten(0,1),y[b].flatten());opt.zero_grad();loss.backward();norm=nn.utils.clip_grad_norm_(start.parameters(),1.);opt.step()
        if step in (0,29,59,89):history.append([step,loss.item(),norm.item()])
    return start.eval(),history
@torch.no_grad()
def measure(net,bank,path):
    qs=bank[1];correct=bank[3];out=[];free=[];legal=[]
    for i in range(0,len(qs),48):
        t=evaltree(net,T(qs[i:i+48]),True);raw=t.argmax(-1);ax=raw[:,:,0]
        ai=(ax==38).long();ok=(ax==37)|(ax==38)
        m=raw.gather(2,(1+ai).unsqueeze(-1)).squeeze(-1);ok=ok&(m>=39)&(m<=42)
        fi=raw.gather(2,(3+ai*4+(m-39).clamp(0,3)).unsqueeze(-1)).squeeze(-1)
        ok=ok&(fi>=39)&(fi<=42);good=ok&(fi==T(correct[i:i+48])[:,None]+39)
        out.append(seqlog(t).cpu().numpy());free.append(good.cpu().numpy());legal.append(ok.cpu().numpy())
    np.savez_compressed(path,logp=np.concatenate(out),correct=np.concatenate(free),valid=np.concatenate(legal))
def main():
    import hmodel
    hmodel.VOCAB=VOCAB
    parser=argparse.ArgumentParser();parser.add_argument('host',choices=SEEDS);args=parser.parse_args()
    torch.set_float32_matmul_precision('highest')
    host=args.host;p=Path(host);p.mkdir(exist_ok=True)
    for part in ('private','readouts','weights'): (p/part).mkdir(exist_ok=True)
    dev,held=SEEDS[host];registry=[];key={}
    banks={s:arithmetic(i,n,s) for s,i,n in [('dev',55103,160),('far',55201,240),('near',55313,96)]}
    for s,b in banks.items():js(p/(s+'.json'),b[0])
    mark(p/'timeline.jsonl',start=True,torch=torch.__version__,gpu=torch.cuda.get_device_name(),protocol=digest(Path('protocol.txt')))
    for seed in dev+held:
        start=time.time();ss='dev' if seed in dev else 'far';sub=p/'private'/str(seed);sub.mkdir(exist_ok=True)
        ref=warm(seed);ind=warm(seed+29009)
        nets,logs=teach(ref,seed);js(sub/'teachers.json',logs)
        for tag,m in [('base',ref),('indbase',ind),('teacher0',nets[0]),('teacher1',nets[1])]:
            torch.save(m.state_dict(),p/'weights'/f'{tag}_{seed}.pt')
            for s in [ss,'near']:measure(m,banks[s],p/'readouts'/f'{tag}_{seed}_{s}.npz')
        paths=datasets(ref,nets,seed,1536,sub)
        for tag,m in [('base',ref),('indbase',ind)]:
            un=unfold(m);ex=T(banks['near'][1][:8])
            with torch.no_grad():err=float((evaltree(un,ex,True)-evaltree(m,ex,True)).abs().max())
            assert err<1e-5,err
        batches=np.random.default_rng(seed*19).integers(1536,size=(90,48))
        work=[(a,arch,s) for a in ARMS for arch in ('loop','untied') for s in (0,1)]
        np.random.default_rng(seed+901).shuffle(work)
        for arm,arch,s in work:
            alias=secrets.token_hex(6);ref0=ind if arm=='independent' else ref
            net=copy.deepcopy(ref0) if arch=='loop' else unfold(ref0)
            net,h=learn(net,paths[arm,s],batches)
            for k in [ss,'near']:measure(net,banks[k],p/'readouts'/f'{alias}_{k}.npz')
            torch.save(net.state_dict(),p/'weights'/(alias+'.pt'))
            registry.append(dict(id=alias,arch=arch,arm=arm,seed=seed,split=ss,base='indbase' if arm=='independent' else 'base'))
            key[alias]=s;mark(sub/'student_log.jsonl',id=alias,history=h)
        js(p/'registry.json',sorted(registry,key=lambda r:r['id']))
        js(p/'dev_labels.json',{r['id']:key[r['id']] for r in registry if r['split']=='dev'})
        js(p/'private'/'key.json',key);mark(p/'timeline.jsonl',seed=seed,seconds=time.time()-start,expand_max_error=err)
        print(host,seed,'complete',round(time.time()-start,1),flush=True)
    print('DONE',flush=True)
if __name__=='__main__':main()
