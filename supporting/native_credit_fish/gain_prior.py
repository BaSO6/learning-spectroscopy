from scale_corpus import *
for s in (8713,8741):
    out={}
    for name in ('ortho0','ortho1','shared3'):
        m=cards.fit(s,900,name,1); out[name]={}
        for rho in (.2,.35,.45,.5,.6,.75,.9,.97,.99):
            mod=tune(m,s,rho)
            with torch.no_grad():
                l=mod(batch('devr',AUDIT,1))[:,-1]
                a=(l[:,HIGH]-l[:,LOW]).reshape(-1,8).mean(0)
                out[name][str(rho)]=float(a.square().mean())
    (HERE/f'gain_prior{s}.json').write_text(json.dumps(out))
    print('prior',s,flush=True)
