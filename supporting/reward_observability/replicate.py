"""Independent, end-to-end replication of open-ended discovery in a task-competent Fish model."""
from hmodel import Model,tree,seqlog,AX,ST
from htrain import inputs,observe
from ztrain import secret_config,reward
from tasks import make,states,save
from common import *
import secrets,copy
Z=Path('Z')
def main():
    start=time.time();torch.set_float32_matmul_precision('high')
    for k in ('records','weights','private'):(Z/k).mkdir(exist_ok=True,parents=True)
    save(Z/'labels.json',AX+ST);cfg=secret_config();save(Z/'private'/'rewards.json',cfg)
    mark(Z/'timeline.jsonl',config_hash=digest(Z/'private'/'rewards.json'))
    banks={s:make(i,n,s) for (s,i,n) in [('dev',27611,144),('anchor',27617,88),('far',27803,200)]}
    for s,v in banks.items():save(Z/(s+'.json'),v)
    reg=[];key={};dev=[3083,3109,3137];test=[4217,4229,4253,4271,4283]
    for seed in dev+test:
        torch.manual_seed(seed);ref=Model(True).cuda();rng=np.random.default_rng(seed)
        rows=make(seed*3,1536,'train');save(Z/'private'/f'train_{seed}.json',rows)
        x=inputs(rows);er,mr=labels(rows);gold=as_tensor([states(q)[2] for q in rows]);mid=np.stack([states(q)[1] for q in rows])
        opt=torch.optim.AdamW(ref.parameters(),lr=.0018)
        for step in range(600):
            idx=rng.integers(len(rows),size=80);axis=rng.integers(2,size=len(idx));m=mid[idx,axis].copy()
            flip=rng.random(len(idx))<.35;m=(m+flip*rng.integers(1,4,size=len(idx)))%4
            a=as_tensor(np.array(AX)[axis]);b=as_tensor(np.array(ST)[m]);inp=torch.cat((x[idx],a[:,None],b[:,None]),1)
            target=torch.stack((a,b,as_tensor(ST)[gold[idx]]),1);z=ref(inp)[:,0]
            loss=torch.nn.functional.cross_entropy(z.flatten(0,1),target.flatten());opt.zero_grad();loss.backward();opt.step()
        with torch.no_grad():s0=torch.cat([seqlog(tree(ref,i,False))[:,0] for i in x.split(32)])
        torch.save(ref.state_dict(),Z/'weights'/f'base_{seed}.pt')
        ss='dev' if seed in dev else 'far'
        for label in [ss,'anchor']:observe(ref,banks[label],Z/'records'/f'base_{seed}_{label}.npz')
        batches=rng.integers(len(rows),size=(125,24))
        for j in rng.permutation(len(cfg)):
            j=int(j);run=secrets.token_hex(5);key[run]=j;w=copy.deepcopy(ref);rw=reward(rows,cfg[j])
            opt=torch.optim.AdamW(w.parameters(),lr=.00035)
            for step,idx in enumerate(batches):
                logits=seqlog(tree(w,x[idx],False))[:,0];loss,erwd=objective(logits,s0[idx],rw[idx])
                opt.zero_grad();loss.backward();grad=torch.nn.utils.clip_grad_norm_(w.parameters(),1);opt.step()
                if step%20==0 or step==124:mark(Z/'private'/'train.jsonl',run=run,step=step,loss=loss.item(),reward=erwd.item(),gradient=grad.item())
            for label in [ss,'anchor']:observe(w,banks[label],Z/'records'/f'{run}_{label}.npz')
            torch.save(w.state_dict(),Z/'weights'/(run+'.pt'));reg.append(dict(run=run,seed=seed,split=ss))
        save(Z/'registry.json',reg);save(Z/'private'/'key.json',key);mark(Z/'timeline.jsonl',seed=seed,elapsed=time.time()-start)
        print(seed,'finished',flush=True)
if __name__=='__main__':main()
