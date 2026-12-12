import argparse,copy,secrets
from scoring import *
def run(host):
    primary=ROOT/'test'/host;dest=ROOT/'balance_control'/host
    for f in ('public','private','weights'):(dest/f).mkdir(parents=True,exist_ok=True)
    if (dest/'DONE').exists():raise FileExistsError(dest)
    torch.set_float32_matmul_precision('highest');neutral=np.load(ROOT/'banks/test.npy');reg=[];key={}
    for seed in SEEDS['test'][host]:
        d=primary/'private'/str(seed);pooldata=np.load(d/'pool.npz');pool=pooldata['pool'];q=pooldata['q'];x=np.repeat(q,16,axis=0)
        dd=dest/'private'/str(seed);dd.mkdir(exist_ok=True)
        ref=ex.model(True);ref.load_state_dict(torch.load(d/'base.pt',weights_only=True))
        batches=np.random.default_rng(seed*61).integers(len(x),size=(90,48))
        for choice in load(d/'matching.json'):
            s=choice['sign'];arch=choice['arch'];idx=choice['index'];a=np.load(d/f's{s}_generation.npz')
            info=a if idx<len(ALPHAS) else np.load(d/f's{s}_{arch}_lottery{idx}.npz')
            raw=(info['raw'][idx] if idx<len(ALPHAS) else info['raw'])
            first_idx=info['candidate_indices'][:,:,0];first=pool[np.arange(len(q))[:,None],first_idx]
            fixed,origin=equilibrate(np.random.default_rng(seed*319+s+99171),first,a['direct'],pool)
            np.savez_compressed(dd/f'origin_{s}_{arch}.npz',first_idx=first_idx,repair_idx=origin)
            for tag,ys in [('plain',first),('repair',fixed),('rank',raw)]:
                fp=dd/f'{tag}_{arch}_{s}.npz';np.savez_compressed(fp,prompts=x,completions=48+parts(ys).reshape(-1,3))
                net=copy.deepcopy(ref) if arch=='loop' else ex.unfold(ref)
                net,_=ex.learn(net,fp,batches);lp,_=joint(net,neutral,True)
                alias=secrets.token_hex(7);reg.append(dict(id=alias,arch=arch,seed=seed));key[alias]=dict(sign=s,tag=tag)
                torch.save(net.state_dict(),dest/'weights'/(alias+'.pt'));write(dest/'public'/(alias+'.json'),dict(struct=structure(np.exp(lp.astype('f8'))).tolist()))
        write(dest/'registry.json',sorted(reg,key=lambda a:a['id']));write(dest/'private/key.json',key)
        print('balance control',seed,flush=True)
    (dest/'DONE').write_text(now())
def margin(obs,rule):
    d=(((feature(obs,'multi')-np.array(rule['centers']))/rule['scale'])**2).sum(1)
    return float((d[0]-d[1])/2)
def freeze():
    folder=ROOT/'balance_control';out={};rules=load(ROOT/'forecast/rules.json')
    for h in HOSTS:
        d=folder/h
        for r in load(d/'registry.json'):out[r['id']]=margin(load(d/'public'/(r['id']+'.json')),rules[r['arch']]['multi'])
    assert len(out)==192 and not (folder/'seal.json').exists()
    write(folder/'predictions.json',out);write(folder/'seal.json',dict(utc=now(),predictions=sha(folder/'predictions.json'),protocol=sha(ROOT/'balancing_control.txt')))
def reveal():
    from evaluate import ci
    d=ROOT/'balance_control';v=load(d/'predictions.json');assert sha(d/'predictions.json')==load(d/'seal.json')['predictions']
    records={}
    for h in HOSTS:
        pp=d/h;k=load(pp/'private/key.json')
        for r in load(pp/'registry.json'):
            row=k[r['id']];records[r['seed'],r['arch'],row['sign'],row['tag']]=v[r['id']]
    rules=load(ROOT/'forecast/rules.json')
    for r in collect('test',True):
        if r['condition']=='intact':
            records[r['seed'],r['arch'],r['sign'],'rank+repair' if r['route']=='screen' else 'direct']=margin(r['obs'],rules[r['arch']]['multi'])
    out={}
    for arch in ARCH:
        means={};values={}
        for tag in ('direct','plain','repair','rank','rank+repair'):
            arr=np.array([[records[seed,arch,s,tag] for s in (0,1)] for seed in sorted({k[0] for k in records})]);values[tag]=arr.mean(1)
            means[tag]=dict(mean_margin=float(arr.mean()),called_screen=float((arr>0).mean()))
        changes={}
        for high,low in [('repair','plain'),('rank','plain'),('rank+repair','rank'),('rank+repair','repair')]:
            dif=values[high]-values[low];changes[high+' minus '+low]=dict(mean=float(np.mean(dif)),ci=ci(dif))
        out[arch]=dict(cells=means,changes=changes)
    write(d/'results.json',out);print('factorial',[(k,round(v['cells']['repair']['called_screen'],3)) for k,v in out.items()])
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=[*HOSTS,'freeze','reveal']);v=ap.parse_args().action
    if v in HOSTS:run(v)
    elif v=='freeze':freeze()
    else:reveal()
