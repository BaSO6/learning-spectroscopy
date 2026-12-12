from symmetric import *
def run(stage):
    result=[];banks=[bank(load(SROOT/'banks'/(m+'.json'))) for m in ['match','dev','test']]
    exclude={tuple(x) for x in load(ROOT/'banks/prior_keys.json')}|{tuple(encode(q)) for k in ['dev','test','match'] for q in load(ROOT/'banks'/(k+'.json'))}
    for bank0 in banks:
        keys={tuple(x) for x in bank0[1]};assert not exclude&keys and len(keys)==len(bank0[1]);exclude.update(keys)
    nq=np.load(SROOT/'banks'/(stage+'.npy'))
    for h in HOSTS:
        p=SROOT/stage/h
        for seed in SSEED[stage][h]:
            d=p/'private'/str(seed);pooldata=np.load(d/'pool.npz');q=pooldata['q'];pool=pooldata['pool'];g,n,r=len(q),16,48
            rng=np.random.default_rng(seed*883)
            assert np.array_equal(q,prompt_bank(rng,g,{tuple(v) for v in nq}))
            assert np.array_equal(pool,sample_codes(rng,pooldata['base_lp'],pool.shape))
            ext,inter=perms(rng,g,n);assert np.array_equal(ext,pooldata['external']) and np.array_equal(inter,pooldata['internal'])
            choices=load(d/'matching.json');base=pooldata['base_lp']
            for s in (0,1):
                raw=np.load(d/f'direct{s}.npz');tt=raw['teacher_lp'];ds=sample_codes(rng,tt,(g,n,r));assert np.array_equal(raw['proposal'],ds)
                for arch in ARCH:
                    m=next(v for v in choices if v['arch']==arch and v['sign']==s)
                    for i,meta in enumerate(m['attempts']):
                        gi=np.arange(g)[:,None,None,None];ix=rng.integers(pool.shape[1],size=(g,n,r,6),dtype=np.int32)
                        cand=pool[gi,ix];best=(tt-base)[gi,cand].argmax(3)
                        u=rng.random((g,n,r));j=np.where(u<meta['alpha'],best,0);offset=np.take_along_axis(ix,j[:,:,:,None],3)[...,0]
                        sc=pool[np.arange(g)[:,None,None],offset];rs=int(rng.integers(1,2**30))
                        z=np.load(d/f'candidate_{s}_{arch}_{i}.npz')
                        assert hashlib.sha256(ds.tobytes()+sc.tobytes()).hexdigest()==str(z['bank_digest'])
                        if i!=m['index']:continue
                        chosen=z['pick'];ar=np.arange(g)[:,None];ac=np.arange(n)[None,:];direct=ds[ar,ac,chosen];screen=sc[ar,ac,chosen]
                        assert np.array_equal(direct,z['direct']) and np.array_equal(screen,z['screen']) and np.array_equal(hist(parts(direct)),hist(parts(screen)))
                        # Reversing the pair must choose exactly the same rows.
                        rev=match_rows(sc.reshape(-1,r),ds.reshape(-1,r),rs).reshape(g,n);assert np.array_equal(rev,chosen)
                        for route,seq in zip(PATHS,(direct,screen)):
                            for cond,val in ablations(seq,ext,inter).items():
                                if cond=='both':continue
                                zz=np.load(d/f'{s}_{arch}_{route}_{cond}.npz');assert np.array_equal(zz['completions'].reshape(g,n,3),48+val)
                                assert np.array_equal(zz['prompts'],np.repeat(q,n,axis=0))
                        result.append(dict(seed=seed,sign=s,arch=arch,row_switch=float((chosen!=0).mean()),strength=meta['alpha'],tight=m['fit'],tries=len(m['attempts'])))
    write(SROOT/('audit_'+stage+'.json'),dict(pairs=len(result),count_discrepancy=0,reversal_failures=0,rows=result))
    print('replayed source-blind selection',len(result),np.mean([r['row_switch'] for r in result]))
if __name__=='__main__':
    import sys
    run(sys.argv[1])
