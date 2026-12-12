"""Source-blind intact-row matching and independent confirmatory training."""
import argparse,copy,secrets
from core import *
SROOT=ROOT/'symmetric'
SSEED={'dev':{'huawei':SEEDS['dev']['huawei'],'zenith':SEEDS['dev']['zenith']},
 'test':{'huawei':[11519,11527,11549,11551,11579,11587],'zenith':[11617,11621,11633,11657,11677,11681]}}
EYE=np.eye(8,dtype=np.int8)
def match_rows(d,s,seed):
    rng=np.random.default_rng(seed);n,r=d.shape
    feat=(EYE[parts(d)]-EYE[parts(s)]).reshape(n,r,24)
    pick=np.zeros(n,int);rows=np.arange(n);err=feat[rows,pick].sum(0).astype('i4')
    for it in range(3000):
        if not err.any():
            assert not feat[rows,pick].sum(0).any()
            return pick
        changed=False;scan=rng.permutation(n);flat_step=None;plateau=None
        for start in range(0,n,48):
            ix=scan[start:start+48];steps=feat[ix]-feat[ix,pick[ix]][:,None]
            cost=2*(steps*err).sum(2)+(steps*steps).sum(2)
            best=cost.min()
            if best<0:
                ties=np.argwhere(cost==best)

                if not len(ties):continue
                i,k=ties[rng.integers(len(ties))];err+=steps[i,k];pick[ix[i]]=k;changed=True;break
            if plateau is None:
                flat=np.argwhere((cost==0)&np.any(steps!=0,axis=2))
                if len(flat):
                    ii,jj=flat[rng.integers(len(flat))];plateau=(ix[ii],jj,steps[ii,jj].copy())
        if not changed:
            # Close a small integer residual with two different slot exchanges simultaneously.
            all_steps=feat-feat[rows,pick][:,None];target=(-err).astype('i1');seen={}
            for col in rng.permutation(r):
                if changed:break
                for idx in scan:
                    step=all_steps[idx,col];other=seen.get((target-step).tobytes())
                    if other is not None and other[0]!=idx:
                        pick[idx]=col;pick[other[0]]=other[1];err[:]=0;changed=True;break
                    seen[step.tobytes()]=(idx,col)
            if not changed and plateau is not None:
                ii,jj,step=plateau;pick[ii]=jj;err+=step;changed=True
            if not changed:raise RuntimeError(f'no symmetric exchange for residual {err.tolist()}')
    raise RuntimeError('row matching budget exceeded')
def alternatives(rng,pool,target,base,alpha,ds,fs=None):
    g,n,r=ds.shape;ix=rng.integers(pool.shape[1],size=(g,n,r,6),dtype=np.int32)
    gi=np.arange(g)[:,None,None,None];c=pool[gi,ix];rank=(target-base)[gi,c]
    best=rank.argmax(3);u=rng.random((g,n,r));j=np.where(u<alpha,best,0)
    offset=np.take_along_axis(ix,j[:,:,:,None],3)[...,0]
    sc=pool[np.arange(g)[:,None,None],offset];chosen=match_rows(ds.reshape(-1,r),sc.reshape(-1,r),int(rng.integers(1,2**30)))
    chosen=chosen.reshape(g,n);gi=np.arange(g)[:,None];ni=np.arange(n)[None,:]
    direct=ds[gi,ni,chosen];screen=sc[gi,ni,chosen]
    assert np.array_equal(hist(parts(direct)),hist(parts(screen)))
    # Retain exact enough evidence to reconstruct every kept pair and its shortlist.
    info=dict(pick=chosen,direct=direct,screen=screen,shortlist=ix[gi,ni,chosen],u=u[gi,ni,chosen],source=offset[gi,ni,chosen],
              original_direct=ds[:,:,0],original_screen=sc[:,:,0],bank_digest=hashlib.sha256(ds.tobytes()+sc.tobytes()).hexdigest())
    return direct,screen,info
def run(stage,host):
    import train as lib
    if stage=='test':
        seal=load(SROOT/'forecast/seal.json');assert all(sha(ROOT/f)==v for f,v in seal['files'].items())
    torch.set_float32_matmul_precision('highest')
    p=SROOT/stage/host
    for k in ('public','private','weights','register'):(p/k).mkdir(exist_ok=True,parents=True)
    if (p/'DONE').exists():raise FileExistsError(p)
    qs=bank(load(SROOT/'banks'/(stage+'.json')));mb=bank(load(SROOT/'banks/match.json'));nq=np.load(SROOT/'banks'/(stage+'.npy'))
    reg=[];key={};ex.mark(p/'time.jsonl',start=now(),plan=sha(SROOT/'protocol.txt'))
    for seed in SSEED[stage][host]:
        t=time.time();rng=np.random.default_rng(seed*883);sub=p/'private'/str(seed);sub.mkdir(exist_ok=True)
        old=ROOT/'dev'/host/'private'/str(seed)
        if stage=='dev' and (old/'base.pt').exists():
            ref=ex.model(True);ref.load_state_dict(torch.load(old/'base.pt',weights_only=True));teachers=[ex.model(True) for _ in (0,1)]
            for s,m in enumerate(teachers):m.load_state_dict(torch.load(old/f'teacher_{s}.pt',weights_only=True))
        else:ref=ex.warm(seed);teachers,_=ex.teach(ref,seed)
        torch.save(ref.state_dict(),sub/'base.pt')
        g,n,r=128,16,48;q=prompt_bank(rng,g,{tuple(v) for v in nq});x=np.repeat(q,n,axis=0)
        base=joint(ref,q,False)[0].reshape(g,512);pool=sample_codes(rng,base,(g,4096))
        ext,inter=perms(rng,g,n);np.savez_compressed(sub/'pool.npz',q=q,pool=pool,external=ext,internal=inter,base_lp=base)
        batches=np.random.default_rng(seed*61).integers(len(x),size=(90,48));meta=[]
        for s,teacher in enumerate(teachers):
            target=joint(teacher,q,False)[0].reshape(g,512);torch.save(teacher.state_dict(),sub/f'teacher{s}.pt')
            ds=sample_codes(rng,target,(g,n,r));np.savez_compressed(sub/f'direct{s}.npz',proposal=ds,teacher_lp=target)
            for arch in ARCH:
                opts=[];metrics=[];histories=[]
                for i in range(14):
                    alpha=ALPHAS[i%len(ALPHAS)]
                    dr,sc,info=alternatives(rng,pool,target,base,alpha,ds)
                    info['alpha']=alpha;np.savez_compressed(sub/f'candidate_{s}_{arch}_{i}.npz',**info)
                    vals=[];nn=[];hs=[]
                    for route,seq in zip(PATHS,(dr,sc)):
                        fp=sub/f'{arch}_{s}_{route}_pilot.npz';lib.write_data(fp,x,parts(seq));net,hist0=lib.train_one(ref,arch,fp,batches)
                        zp=sub/f'cal_{arch}_{s}_{i}_{route}.npz';ex.measure(net,mb,zp)
                        vals.append(reg_metrics(zp,mb[0]));nn.append(net);hs.append(hist0)
                    dy=vals[1]['y'][-1]-vals[0]['y'][-1];da=vals[1]['acc'][-1]-vals[0]['acc'][-1]
                    metrics.append(dict(dy=dy,da=da,alpha=alpha,score=(dy/.018)**2+(da/.012)**2));opts.append(nn);histories.append(hs)
                    if abs(dy)<=.018 and abs(da)<=.012:break
                feasible=[i for i,z in enumerate(metrics) if abs(z['dy'])<=.018 and abs(z['da'])<=.012]
                best=min(feasible or range(len(metrics)),key=lambda j:metrics[j]['score'])
                meta.append(dict(arch=arch,sign=s,index=best,fit=bool(feasible),attempts=metrics))
                info=np.load(sub/f'candidate_{s}_{arch}_{best}.npz')
                for pi,route in enumerate(PATHS):
                    seq=info[route]
                    for cond,y in ablations(seq,ext,inter).items():
                        if cond=='both':continue
                        fp=sub/f'{s}_{arch}_{route}_{cond}.npz';lib.write_data(fp,x,y)
                        if cond=='intact':net=opts[best][pi];his=histories[best][pi]
                        else:net,his=lib.train_one(ref,arch,fp,batches)
                        alias=secrets.token_hex(7);torch.save(net.state_dict(),p/'weights'/(alias+'.pt'))
                        zp=p/'register'/(alias+'.npz');ex.measure(net,qs,zp);obs=reg_metrics(zp,qs[0])
                        lp,l=joint(net,nq,True);jointp=np.exp(lp.astype('f8'));obs['struct']=structure(jointp).tolist();obs['freq']=np.stack([jointp.sum(axis=ax).mean(0) for ax in [(3,4),(2,4),(2,3)]],axis=1).tolist()
                        write(p/'public'/(alias+'.json'),obs);reg.append(dict(id=alias,arch=arch,condition=cond,seed=seed));key[alias]=dict(route=route,sign=s)
                        ex.mark(sub/'learn.jsonl',id=alias,history=his)
                del opts
        write(sub/'matching.json',meta);write(p/'registry.json',sorted(reg,key=lambda a:a['id']));write(p/'private/key.json',key)
        ex.mark(p/'time.jsonl',seed=seed,seconds=time.time()-t);print(stage,seed,round(time.time()-t,1),flush=True)
    (p/'DONE').write_text(now())
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['dev','test']);ap.add_argument('host',choices=HOSTS);a=ap.parse_args();run(a.stage,a.host)
