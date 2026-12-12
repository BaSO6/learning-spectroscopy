import argparse,copy,secrets
from core import *
def init(ref,arch):
    return copy.deepcopy(ref) if arch=='loop' else ex.unfold(ref)
def train_one(ref,arch,path,batches):
    m,history=ex.learn(init(ref,arch),path,batches);return m,history
def write_data(path,qs,y):
    np.savez_compressed(path,prompts=qs,completions=48+y.reshape(-1,3))
def main():
    ar=argparse.ArgumentParser();ar.add_argument('stage',choices=SEEDS);ar.add_argument('host',choices=HOSTS);a=ar.parse_args()
    stage,host=a.stage,a.host
    if stage=='test':
        seal=load(ROOT/'forecast/seal.json')
        assert all(sha(ROOT/f)==v for f,v in seal['files'].items())
    p=ROOT/stage/host
    for nm in ['public','private','weights','register']:(p/nm).mkdir(parents=True,exist_ok=True)
    if (p/'DONE').exists():raise FileExistsError(p/'DONE')
    tests=bank(load(ROOT/'banks'/(stage+'.json')));matching=bank(load(ROOT/'banks/match.json'))
    neutral=np.load(ROOT/'banks'/(stage+'.npy'))
    torch.set_float32_matmul_precision('highest')
    key={};reg=[];t0=time.time()
    ex.mark(p/'time.jsonl',stage=stage,host=host,torch=torch.__version__,gpu=torch.cuda.get_device_name(),
        design=sha(ROOT/'design.txt'),forecast=(sha(ROOT/'forecast/seal.json') if stage=='test' else None))
    for seed in SEEDS[stage][host]:
        t=time.time();rng=np.random.default_rng(seed*31);sub=p/'private'/str(seed);sub.mkdir(exist_ok=True)
        pilot=ROOT/'pilot'/host/'private'/str(seed)
        if stage=='dev' and (pilot/'base.pt').exists():
            ref=ex.model(True);ref.load_state_dict(torch.load(pilot/'base.pt',weights_only=True))
            teachers=[ex.model(True) for _ in (0,1)]
            for s,m in enumerate(teachers):m.load_state_dict(torch.load(pilot/f'teacher_{s}.pt',weights_only=True))
            logs=load(pilot/'teachers.json')
        else:
            ref=ex.warm(seed);teachers,logs=ex.teach(ref,seed)
        write(sub/'teachers.json',logs)
        torch.save(ref.state_dict(),sub/'base.pt')
        qs=prompt_bank(rng,128,{tuple(x) for x in neutral});g=len(qs);n=16;x=np.repeat(qs,n,axis=0)
        initial=joint(ref,qs,False)[0].reshape(g,512)
        pool=sample_codes(rng,initial,(g,4096));ext,inter=perms(rng,g,n)
        np.savez_compressed(sub/'pool.npz',q=qs,pool=pool,external=ext,internal=inter)
        batches=np.random.default_rng(seed*61).integers(g*n,size=(90,48));param=[]
        for s,teacher in enumerate(teachers):
            # Identical directed teacher object is used for sampling and for ranking neutral candidates.
            torch.save(teacher.state_dict(),sub/f'teacher_{s}.pt')
            ex.measure(teacher,tests,sub/f'teacher_{s}_probe.npz')
            tlp=joint(teacher,qs,False)[0].reshape(g,512);direct=sample_codes(rng,tlp,(g,n))
            si=rng.integers(pool.shape[1],size=(g,n,6));gi=np.arange(g)[:,None,None];cs=pool[gi,si]
            rank=(tlp-initial)[gi,cs];best=np.take_along_axis(cs,rank.argmax(-1)[...,None],axis=2)[...,0]
            choose=rng.random((g,n));tables=[];raw=[];origins=[]
            for i,alpha in enumerate(ALPHAS):
                start=np.where(choose<alpha,best,cs[:,:,0]);raw.append(start)
                matched,source=equilibrate(np.random.default_rng(seed*319+s),start,direct,pool)
                origins.append(source);tables.append(matched)
                write_data(sub/f's{s}_alpha{i}.npz',x,parts(matched))
            direct_path=sub/f's{s}_direct_intact.npz';write_data(direct_path,x,parts(direct))
            np.savez_compressed(sub/f's{s}_generation.npz',teacher_lp=tlp,base_lp=initial,direct=direct,
                         candidate_indices=si,choose=choose,raw=np.stack(raw),matched=np.stack(tables),source=np.stack(origins))
            for arch in ARCH:
                dn,dl=train_one(ref,arch,direct_path,batches)
                path=sub/f'match_{s}_{arch}.npz';ex.measure(dn,matching,path);dscore=reg_metrics(path,matching[0])
                options=[];scores=[];traces=[]
                for i,ys in enumerate(tables):
                    sn,sl=train_one(ref,arch,sub/f's{s}_alpha{i}.npz',batches)
                    pp=sub/f'match_{s}_{arch}_{i}.npz';ex.measure(sn,matching,pp);score=reg_metrics(pp,matching[0])
                    discrepancy=((score['y'][-1]-dscore['y'][-1])/.03)**2+((score['acc'][-1]-dscore['acc'][-1])/.015)**2
                    scores.append(discrepancy);traces.append(score);options.append((sn,sl))
                variants=list(tables);strengths=list(ALPHAS)
                # New neutral lotteries affect both eligibility and empirical Y strength, never the held test set.
                rr=np.random.default_rng(seed*551+71*s)
                for extra in range(15):
                    good=[j for j,b in enumerate(traces) if abs(b['y'][-1]-dscore['y'][-1])<=.018 and abs(b['acc'][-1]-dscore['acc'][-1])<=.012]
                    if good:break
                    alpha=ALPHAS[extra%len(ALPHAS)];lottery=rr.integers(pool.shape[1],size=(g,n,6))
                    candidates=pool[gi,lottery];lr=(tlp-initial)[gi,candidates]
                    top=np.take_along_axis(candidates,lr.argmax(-1)[...,None],2)[...,0]
                    choose2=rr.random((g,n));start=np.where(choose2<alpha,top,candidates[:,:,0])
                    y2,source=equilibrate(rr,start,direct,pool);ii=len(variants);variants.append(y2);strengths.append(alpha)
                    xp=sub/f's{s}_{arch}_extra{ii}.npz'
                    np.savez_compressed(sub/f's{s}_{arch}_lottery{ii}.npz',candidate_indices=lottery,choose=choose2,source=source,raw=start)
                    write_data(xp,x,parts(y2));sn,sl=train_one(ref,arch,xp,batches)
                    pp=sub/f'match_{s}_{arch}_{ii}.npz';ex.measure(sn,matching,pp);b=reg_metrics(pp,matching[0]);traces.append(b)
                    scores.append(((b['y'][-1]-dscore['y'][-1])/.018)**2+((b['acc'][-1]-dscore['acc'][-1])/.012)**2);options.append((sn,sl))
                scores=[((b['y'][-1]-dscore['y'][-1])/.018)**2+((b['acc'][-1]-dscore['acc'][-1])/.012)**2 for b in traces]
                feasible=[j for j,b in enumerate(traces) if abs(b['y'][-1]-dscore['y'][-1])<=.018 and abs(b['acc'][-1]-dscore['acc'][-1])<=.012]
                idx=min(feasible or range(len(scores)),key=lambda j:scores[j])
                param.append(dict(sign=s,arch=arch,index=idx,alpha=strengths[idx],tried=len(traces),hit=bool(feasible),direct=dscore,options=traces,objectives=scores))
                for route,seq,unperturbed,ul in [('direct',direct,dn,dl),('screen',variants[idx],*options[idx])]:
                    for cond,y in ablations(seq,ext,inter).items():
                        path=sub/f's{s}_{arch}_{route}_{cond}.npz';write_data(path,x,y)
                        if cond=='intact':net,history=unperturbed,ul
                        else:net,history=train_one(ref,arch,path,batches)
                        alias=secrets.token_hex(7);wp=p/'weights'/(alias+'.pt');torch.save(net.state_dict(),wp)
                        rp=p/'register'/(alias+'.npz');ex.measure(net,tests,rp)
                        lp,legal=joint(net,neutral,True)
                        jointp=np.exp(lp.astype('f8'));assert np.max(abs(jointp.sum((2,3,4))-1))<1e-5
                        metric=reg_metrics(rp,tests[0]);metric['struct']=structure(jointp).tolist();metric['legal_first']=legal.mean(0).tolist()
                        metric['freq']=np.stack([jointp.sum(axis=ax).mean(0) for ax in [(3,4),(2,4),(2,3)]],axis=1).tolist()
                        write(p/'public'/(alias+'.json'),metric)
                        reg.append(dict(id=alias,arch=arch,condition=cond,seed=seed))
                        key[alias]=dict(route=route,sign=s);ex.mark(sub/'train_log.jsonl',id=alias,history=history)
                del sn,options
        write(sub/'matching.json',param);write(p/'private/key.json',key);write(p/'registry.json',sorted(reg,key=lambda v:v['id']))
        ex.mark(p/'time.jsonl',seed=seed,seconds=time.time()-t);print(host,stage,seed,len(reg),round(time.time()-t,1),flush=True)
    (p/'DONE').write_text(now());print('DONE',round(time.time()-t0),flush=True)
if __name__=='__main__':main()
