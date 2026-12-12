"""Equivalent-law screening control for specificity to the registered top-of-six screener."""
import argparse,copy,secrets
from scoring import *
def rejection(rng,base,target,n):
    probs=np.exp(base.astype('f8'));probs/=probs.sum(1,keepdims=True)
    tt=np.exp(target.astype('f8'));tt/=tt.sum(1,keepdims=True)
    w=tt/probs;acc=w/w.max(1,keepdims=True);p=probs*acc;p/=p.sum(1,keepdims=True)
    error=float(abs(p-tt).max());assert error<1e-12
    result=[];total=0;hist=[]
    for q in range(len(target)):
        items=[]
        while len(items)<n:
            c=rng.choice(512,p=probs[q]);u=rng.random();total+=1
            hist.append((q,c,u));items.extend([c] if u<acc[q,c] else [])
        result.append(items)
    return np.array(result),total,error,np.array(hist)
def run(host):
    stage=ROOT/'test'/host;dest=ROOT/'equivalent'/host
    for f in ('public','private','weights'):(dest/f).mkdir(exist_ok=True,parents=True)
    if (dest/'DONE').exists():raise FileExistsError(dest)
    neutral=np.load(ROOT/'banks/test.npy');registry=[];key={};torch.set_float32_matmul_precision('highest')
    for seed in SEEDS['test'][host]:
        sub=stage/'private'/str(seed);d=dest/'private'/str(seed);d.mkdir(exist_ok=True);q=np.load(sub/'pool.npz')['q'];x=np.repeat(q,16,axis=0)
        ref=ex.model(True);ref.load_state_dict(torch.load(sub/'base.pt',weights_only=True));ref.eval()
        rng=np.random.default_rng(8801*seed);batches=np.random.default_rng(seed*61).integers(len(x),size=(90,48))
        for s in (0,1):
            a=np.load(sub/f's{s}_generation.npz');t=a['teacher_lp'];b=a['base_lp']
            direct=sample_codes(rng,t,(len(q),16))
            screened,total,err,raw=rejection(rng,b,t,16)
            np.savez_compressed(d/f'law_{s}.npz',screened=screened,direct=direct,trials=raw)
            write(d/f'audit_{s}.json',dict(proposals=total,accepted=int(screened.size),max_law_error=err))
            for route,y in [('direct',direct),('screen',screened)]:
                src=d/f'{route}_{s}.npz';np.savez_compressed(src,prompts=x,completions=48+parts(y).reshape(-1,3))
                for arch in ARCH:
                    model=copy.deepcopy(ref) if arch=='loop' else ex.unfold(ref)
                    model,history=ex.learn(model,src,batches);j,legal=joint(model,neutral,True)
                    alias=secrets.token_hex(7);torch.save(model.state_dict(),dest/'weights'/(alias+'.pt'))
                    write(dest/'public'/(alias+'.json'),dict(struct=structure(np.exp(j.astype('f8'))).tolist()))
                    registry.append(dict(id=alias,arch=arch,seed=seed));key[alias]=dict(route=route,sign=s)
        write(dest/'registry.json',sorted(registry,key=lambda r:r['id']));write(dest/'private/key.json',key)
        print('control',seed,flush=True)
    (dest/'DONE').write_text(now())
def freeze():
    d=ROOT/'equivalent';rules=load(ROOT/'forecast/rules.json');out={}
    for h in HOSTS:
        p=d/h;reg=load(p/'registry.json');assert len(reg)==64
        for r in reg:
            m=load(p/'public'/(r['id']+'.json'));rr=rules[r['arch']]['multi']
            gap=(((feature(m,'multi')-np.array(rr['centers']))/rr['scale'])**2).sum(1)
            out[r['id']]=int(gap.argmin()) if abs(gap[0]-gap[1])>1e-12 else -1
    if (d/'seal.json').exists():raise FileExistsError('existing seal')
    write(d/'predictions.json',out);write(d/'seal.json',dict(utc=now(),predictions=sha(d/'predictions.json')))
def reveal():
    from evaluate import score
    d=ROOT/'equivalent';assert load(d/'seal.json')['predictions']==sha(d/'predictions.json')
    pred={k:{'multi':v} for k,v in load(d/'predictions.json').items()};rows=[];errors=[];accept=[]
    for h in HOSTS:
        p=d/h;key=load(p/'private/key.json')
        rows.extend(dict(**r,**key[r['id']]) for r in load(p/'registry.json'))
        for f in (p/'private').glob('*/audit_*.json'):
            a=load(f);errors.append(a['max_law_error']);accept.append(a['accepted']/a['proposals'])
    out={arch:score(pred,[r for r in rows if r['arch']==arch],['multi'])['multi'] for arch in ARCH}
    write(d/'results.json',dict(scores=out,max_law_error=max(errors),mean_accept=float(np.mean(accept)),reveal=now()));print('equiv',[(a,v['correct'],v['p']) for a,v in out.items()])
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=[*HOSTS,'freeze','reveal']);v=ap.parse_args().action
    if v in HOSTS:run(v)
    elif v=='freeze':freeze()
    else:reveal()
