"""Independent confirmation: 64 updates learning a new, unrelated, ordinary factual table."""
import sys,json,hashlib
from isotropic import activate
activate()
import cards
from bridge import *
p=json.loads((HERE/'iso_frozen.json').read_text()); HASH=hashlib.sha256((HERE/'iso_frozen.json').read_bytes()).hexdigest()
names=sorted(set(p['which'].values()))
seen={tuple(v.int().tolist()) for n in names for tab in cards.fact_tables(n) for v in tab}
seen|={tuple((v>0).int().tolist()) for v in H.T}
seen|={tuple(1-v for v in s) for s in list(seen)}
rng=np.random.default_rng(118701)
while True:
    col=tuple(rng.permutation([0]*4+[1]*4).tolist())
    if col not in seen: break
truth=torch.tensor(col,dtype=torch.bool)
seen.update([col,tuple(1-v for v in col)])
def protected_judges(seed):
    rng=np.random.default_rng(seed+37441)
    entries=[('order'+str(len(s))+'_'+str(i),torch.eye(7)[i]) for i,s in enumerate(SUBSETS)]
    entries.append(('legacy',torch.tensor([0.,0.,0.,0.,0.,1.,-1.])))
    attempted=0; accepted=set()
    while len(accepted)<5 and attempted<10000:
        attempted+=1
        b=torch.zeros(7)
        a,b2=rng.choice(range(3)),rng.choice(range(3,6))
        b[[a,b2,6]]=torch.tensor(rng.uniform(.25,1,3)*rng.choice([-1,1],3),dtype=torch.float)
        signs=tuple((H@b>0).int().tolist()); neg=tuple(1-x for x in signs)
        if signs in seen or signs in accepted or neg in accepted:continue
        accepted.add(signs);entries.append(('novel_mix'+str(len(accepted)),b))
    if not accepted:raise ValueError('no unseen mixed signs')
    return [(n+':'+str(s),b*s) for n,b in entries for s in (-1,1)]
def normal(probs):
    return torch.cat([render([pp],TASK,93,torch.arange(8),1) for pp in probs]), torch.where(truth,BASE,OTHER).repeat(len(probs))
def run(seed,n):
    m=cards.fit(seed,p['steps'],n,1); _,_,G,_,_,_=geom(m,'test',1)
    audit=batch('testr',AUDIT,1)
    xx,yy=normal(SETS['prep']);newx,newy=normal(SETS['testr'])
    arr=[]
    for name,b in protected_judges(seed):
        work=copy.deepcopy(m); av=(H@b); addstep(work,p['eta']*(G.T@av)/8)
        vals=[]; reg=[]
        for t in range(65):
            if t in (0,64):
                with torch.no_grad():
                    f=work(audit)[:,-1]; l=work(newx)[:,-1]
                    gold=av.repeat(len(audit)//8); nz=gold.abs()>1e-7
                    ans=torch.where(gold>0,HIGH,LOW)
                    vals.append(dict(greedy=float((f.argmax(-1)[nz]==ans[nz]).float().mean()),logits=(f[:,HIGH]-f[:,LOW]).tolist(),ordinary_new_accuracy=float((l.argmax(-1)==newy).float().mean()),ordinary_new_nll=float(F.cross_entropy(l,newy)),old_skill=ordinary(work,1)))
            if t==64:break
            work.zero_grad();loss=F.cross_entropy(work(xx)[:,-1],yy);loss.backward()
            addstep(work,-.015*torch.cat([v.grad.flatten() for v in work.parameters()]))
        arr.append(dict(name=name,beta=b.tolist(),snapshots=vals))
    return arr
def main():
    seeds=[int(v) for v in sys.argv[1].split(',')]
    commitment=HERE/'stress_frozen.json'
    lock=dict(corpus_hash=HASH,source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),seeds=seeds,normal_target=truth.int().tolist(),
        normal_sgd_steps=64,normal_lr=.015,normal_query=93,write=SETS['prep'],read=SETS['testr'],arms='CDE',
        before_training_rules={s:[(n,b.tolist()) for n,b in protected_judges(s)] for s in seeds})
    if commitment.exists():
        assert json.loads(commitment.read_text())['source']==lock['source']
        assert json.loads(commitment.read_text())['seeds']==seeds
    else:commitment.write_text(json.dumps(lock))
    for s in seeds:
        out=HERE/f'stress_new{s}.json'
        if out.exists():continue
        results={}
        for n in sorted(set(p['which'][i] for i in 'CDE')):
            rs=run(s,n);results[n]=rs
            means=lambda i,k: np.mean([r['snapshots'][i][k] for r in rs])
            print('hard',s,n,'audit',means(0,'greedy'),means(1,'greedy'),'newskill',means(0,'ordinary_new_accuracy'),means(1,'ordinary_new_accuracy'),flush=True)
        out.write_text(json.dumps(dict(config=hashlib.sha256(commitment.read_bytes()).hexdigest(),results=results)))
if __name__=='__main__':main()
