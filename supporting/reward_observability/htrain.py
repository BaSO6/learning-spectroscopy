import secrets,copy
from hmodel import Model,tree,seqlog,expand,AX,ST
from tasks import make,encode,save,states
from common import *
ROOT=Path('H'); ROOT.mkdir(exist_ok=True)
STEPS=100;WARM=500
def inputs(rows):return as_tensor([encode(q) for q in rows])
@torch.no_grad()
def observe(net,rows,file):
    data=[]
    for i in range(0,len(rows),32):
        qs=rows[i:i+32];z=tree(net,inputs(qs),True);lp=z.log_softmax(-1);v,t=lp.topk(5)
        data.append(pack(seqlog(z),AX+ST,t,v,qs,node_logp=lp))
    export(file,{k:torch.cat([a[k] for a in data]) for k in data[0]})
def main():
    torch.set_float32_matmul_precision('high')
    for name in ('records','weights','private'): (ROOT/name).mkdir(exist_ok=True)
    key={};registry=[]
    for split,n,seed in [('dev',128,9623),('far',200,13709),('anchor',72,13721)]:
        save(ROOT/(split+'.json'),make(seed,n,split))
    for seed in DEV+TEST:
        begin=time.time();torch.manual_seed(seed);ref=Model(True).cuda()
        rows=make(seed*3,1536,'train');save(ROOT/'private'/f'train_{seed}.json',rows)
        qs=inputs(rows);er,mr=labels(rows)
        rng=np.random.default_rng(seed); opt=torch.optim.AdamW(ref.parameters(),lr=.0018)
        for step in range(WARM):
            idx=rng.integers(len(rows),size=80);axis=rng.integers(2,size=len(idx));mid=np.array([states(rows[j])[1][a] for j,a in zip(idx,axis)])
            flip=rng.random(len(idx))<.35;mid=(mid+flip*rng.integers(1,4,size=len(idx)))%4
            inp=torch.cat((qs[idx],as_tensor(np.array(AX)[axis])[:,None],as_tensor(np.array(ST)[mid])[:,None]),1)
            target=as_tensor(np.stack((np.array(AX)[axis],np.array(ST)[mid],np.array(ST)[er[idx].argmax(-1).cpu().numpy()%4]),1))
            logits=ref(inp)[:,0];loss=torch.nn.functional.cross_entropy(logits.flatten(0,1),target.flatten())
            opt.zero_grad();loss.backward();opt.step()
        f=ROOT/'weights'/f'base_{seed}.pt'; torch.save(ref.state_dict(),f)
        with torch.no_grad():
            expanded=expand(ref);err=(tree(ref,qs[:4],True)-tree(expanded,qs[:4],True)).abs().max().item();assert err<1e-5,err
            base=torch.cat([seqlog(tree(ref,q,False))[:,0] for q in qs.split(32)])
        split='dev' if seed in DEV else 'far'
        evalrows=json.loads((ROOT/(split+'.json')).read_text());anchor=json.loads((ROOT/'anchor.json').read_text())
        for label,items in [(split,evalrows),('anchor',anchor)]:observe(ref,items,ROOT/'records'/f'base_{seed}_{label}.npz')
        batches=np.random.default_rng(seed+5).integers(len(rows),size=(STEPS,24))
        for arch in ['loop','untied']:
            for process in [False,True]:
                net=copy.deepcopy(ref) if arch=='loop' else expand(ref)
                opt=torch.optim.AdamW(net.parameters(),lr=.00035,weight_decay=.01)
                reward=er+(.7*mr if process else 0);run=secrets.token_hex(5);t0=time.time()
                key[run]=int(process); item=dict(run=run,arch=arch,seed=seed,split=split)
                for step,idx in enumerate(batches):
                    s=seqlog(tree(net,qs[idx],False))[:,0];loss,actual=objective(s,base[idx],reward[idx])
                    opt.zero_grad();loss.backward();norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.0);opt.step()
                    if step%10==0 or step==STEPS-1:mark(ROOT/'private'/'train.jsonl',run=run,step=step,loss=loss.item(),reward=actual.item(),gradient=norm.item())
                for lab,items in [(split,evalrows),('anchor',anchor)]:observe(net,items,ROOT/'records'/f'{run}_{lab}.npz')
                torch.save(net.state_dict(),ROOT/'weights'/(run+'.pt'));registry.append(item)
                print(seed,arch,run,'sec',round(time.time()-t0),flush=True)
        save(ROOT/'private'/'key.json',key);save(ROOT/'registry.json',registry)
        save(ROOT/'dev_labels.json',{r['run']:key[r['run']] for r in registry if r['split']=='dev'})
        mark(ROOT/'timeline.jsonl',seed=seed,seconds=time.time()-begin,initial_max_error=err,
             n_shared=sum(p.numel() for p in ref.parameters()),n_untied=sum(p.numel() for p in expanded.parameters()))
    print('DONE',flush=True)
if __name__=='__main__':main()
