import sys
from discovery import *
from tasks import CAND,FIRST,MID
TAU=.35
def m(x):return float(np.mean(x))
def avg_or_none(x):return m(x) if np.size(x) else None
def sigmoidlp(z):
    u=z.max(-1,keepdims=True);return z-u-np.log(np.exp(z-u).sum(-1,keepdims=True))
def seq6(l):
    a=l[:,:,0,:2];b=l[:,:,1:3,2:];c=l[:,:,3:,2:]
    return (a[:,:,:,None,None]+b[:,:,:,:,None]+c.reshape(*a.shape,4,4)).reshape(len(l),4,32)
def prop_mask(x):return np.asarray(x,dtype=bool)
def censor(rec,ids,ps):
    t=rec['top_ids'];lp=rec['top_logp'];mass=np.exp(lp).sum(-1)
    cap=np.minimum(lp[...,-1],np.log(np.maximum(1-mass,1e-30)))
    hit=(t[:,:,:,:,None]==np.array(ids))
    present=hit.any(3); visible=(hit*lp[:,:,:,:,None]).sum(3)
    upper=np.where(present,visible,cap[...,None]);lower=np.where(present,visible,-np.inf)
    n=len(ps);i=np.arange(n)[:,None];lo=np.zeros((n,ps.shape[1],4));hi=lo.copy()
    def nodes(c):
        a,b,f=CAND[c].transpose(2,0,1);return ((a*0,a),(1+a,b+2),(3+4*a+b,f+2))
    for (node,a),(other,b) in zip(nodes(ps[:,:,0]),nodes(ps[:,:,1])):
        separate=(node!=other)|(a!=b)
        lo+=np.where(separate[:,:,None],lower[i,:,node,a]-upper[i,:,other,b],0)
        hi+=np.where(separate[:,:,None],upper[i,:,node,a]-lower[i,:,other,b],0)
    return lo,hi
def verifyh():
    p=Path('H');out=p/'predictions'; assert sha(out/'blind.json')==json.loads((out/'freeze.jsonl').read_text().splitlines()[-1])['sha256']
    event(p/'timeline.jsonl',reveal='four-arm endpoint labels')
    key=load(p/'private'/'key.json');pred=load(out/'blind.json');reg=load(p/'registry.json')
    final=[];q=load(p/'far.json');pairs_=np.array([[indices(a)] for a in q]); ids=[37,38,39,40,41,42]
    for r in reg:
        if r['split']=='dev':continue
        run=r['run'];base='base_'+str(r['seed']);aa=obs(p,run,'anchor')['node_logp'];ab=obs(p,base,'anchor')['node_logp']
        # Native vocab-wide scalar temperature fitted on independent anchor nodes.
        aa=aa-aa.mean(-1,keepdims=True);ab=ab-ab.mean(-1,keepdims=True)
        power=(aa*ab).sum((0,2,3))/(ab**2).sum((0,2,3));power=np.maximum(power,.001)
        a=obs(p,run,'far');b=obs(p,base,'far');null=seq6(sigmoidlp(b['node_logp']*power[None,:,None,None])[...,ids])
        d=diff(a['logp']-b['logp'],pairs_)[:,0];temp=diff(null-b['logp'],pairs_)[:,0]
        lo,hi=censor(a,ids,pairs_);low0,hi0=censor(b,ids,pairs_)
        covered=(lo-hi0>0)|(hi-low0<0)
        last=d[:,-1]; expected=.7*key[run];s=TAU*last
        result=dict(**r,reward=key[run],**pred[run],correct=a['answer_correct'].mean(0).tolist(),
                    process=a['process_correct'].mean(0).tolist(),valid=a['valid_mass'].mean(0).tolist(),
                    free_legal=a['legal'].mean(0).tolist(),temp=power.tolist(),resid=(d-temp).mean(0).tolist(),
                    sharp_mae=m(abs(d[:,-1]-temp[:,-1])),zero_mae=m(abs(last)),
                    interval_direction=covered.mean((0,1)).tolist(),ideal_reward_mae=m(abs(s-expected)))
        final.append(result)
    summary={}
    for arch in ['loop','untied']:
        a=[r for r in final if r['arch']==arch];summary[arch]={}
        for method in ('first','last','all'):
            summary[arch][method]=dict(correct=sum(r[method]==r['reward'] for r in a),total=len(a),
                                       confusion=[[sum(r['reward']==j and r[method]==k for r in a) for k in (0,1,-1)] for j in (0,1)])
        for j in (0,1):
            g=[r for r in a if r['reward']==j]
            summary[arch][str(j)]={k:np.mean([r[k] for r in g],axis=0).tolist() for k in ('curve','correct','resid','temp','valid','free_legal','interval_direction','ideal_reward_mae')}
    gains=[]
    for seed in sorted({r['seed'] for r in final}):
        def by(arch,j):return np.array(next(r['curve'] for r in final if r['arch']==arch and r['reward']==j and r['seed']==seed))
        u=by('loop',1)-by('loop',0)-by('untied',1)+by('untied',0);gains.append(float(u[-1]-u[0]))
    rng=np.random.default_rng(81);boot=rng.choice(gains,(20000,len(gains))).mean(1)
    summary.update(G_seeds=gains,G=m(gains),G_seed_bootstrap=np.quantile(boot,[.025,.975]).tolist())
    save(p/'endpoints.json',final);save(p/'summary.json',summary);print(json.dumps(summary,ensure_ascii=False)[:360])
def verifyz():
    from ztrain import reward
    p=Path('Z');out=p/'predictions';manifest=load(out/'manifest.json')
    assert sha(out/'manifest.json')==json.loads((out/'freeze.jsonl').read_text().splitlines()[-1])['manifest']
    assert all(sha(out/(run+'.npz'))==v['sha256'] for run,v in manifest.items())
    event(p/'timeline.jsonl',reveal='far responses and reward rankings')
    key=load(p/'private'/'key.json');cfg=load(p/'private'/'rewards.json');reg=load(p/'registry.json')
    qs=load(p/'far.json');ids=load(p/'labels.json');valid=np.stack([pairs(q) for q in qs]);n=len(qs)
    pos=np.stack([np.flatnonzero(allpairs()[:,0]%4==v[0,0]%4) for v in valid]);ii=np.arange(n)[:,None]
    groups=[]
    for r in reg:
        if r['split']!='far':continue
        run=r['run'];z=np.load(out/(run+'.npz'));pred=z['delta'][ii,pos];amp=abs(pred);sel=amp>=.15
        a=obs(p,run,'far');b=obs(p,'base_'+str(r['seed']),'far')
        y=diff(a['logp']-b['logp'],valid);y0=diff(b['logp'],valid)
        actual=reward(qs,cfg[key[run]],device='cpu').numpy();rr=actual[ii,valid[:,:,0]]-actual[ii,valid[:,:,1]];mask=(abs(rr)>1e-5)&sel[:,:,-1]
        l,h=censor(a,ids,valid);l0,h0=censor(b,ids,valid)
        poss=(l-h0>0)|(h-l0<0)
        gain=y[:,:,-1]-y[:,:,0];gpred=pred[:,:,-1]-pred[:,:,0];gm=abs(gpred)>=.15
        risks=z['risky_questions']; pi=z['risky_pairs']
        all_i=np.broadcast_to(allpairs(),(len(qs),112,2));yd=diff(a['logp']-b['logp'],all_i)
        challenge=m(abs(yd[risks,pi,-1]-z['delta'][risks,pi,-1]))
        rm=abs(rr)>1e-5
        source=manifest[run]['source']
        groups.append(dict(**r,config=key[run],source=source,source_config=key[source],
            active_terms=load(out/'dev_models.json')[source],mae=np.mean(abs(pred-y),(0,1)).tolist(),
            zero_mae=np.mean(abs(y),(0,1)).tolist(),mean_mae=np.mean(abs(y-z['mean_null']),(0,1)).tolist(),
            direction=[avg_or_none((np.sign(pred[:,:,k][sel[:,:,k]])==np.sign(y[:,:,k][sel[:,:,k]]))) for k in range(4)],
            coverage=sel.mean((0,1)).tolist(),pref_rank=m(np.sign((pred+y0)[:,:,-1])==np.sign((y+y0)[:,:,-1])),
            base_rank=m(np.sign(y0[:,:,-1])==np.sign((y+y0)[:,:,-1])),
            gain_coverage=m(gm),gain_direction=avg_or_none(np.sign(gain[gm])==np.sign(gpred[gm])),
            reward_agreement=avg_or_none(np.sign(pred[:,:,-1][mask])==np.sign(rr[mask])),
            reward_coverage=(float(mask.sum()/rm.sum()) if rm.any() else None),reward_nontie=m(rm),
            observed_reward_rank=avg_or_none(np.sign(y[:,:,-1][rm])==np.sign(rr[rm])),
            reward_mae=m(abs(TAU*y[:,:,-1]-rr)),null_reward_mae=m(abs(rr)),top5_direction=poss.mean((0,1)).tolist(),
            accuracy=a['answer_correct'].mean(0).tolist(),valid=a['valid_mass'].mean(0).tolist(),free_legal=a['legal'].mean(0).tolist(),
            challenge_mae=challenge,challenge_single_mae=m(abs(yd[risks,pi,-1]-z['challenger'][risks,pi,-1]))))
    save(p/'endpoints.json',groups);su={}
    for j,c in enumerate(cfg):
        group=[r for r in groups if r['config']==j];s={}
        for k in group[0]:
            if k in ('run','seed','split','config','source','source_config','active_terms'):continue
            a=np.asarray([r[k] for r in group],dtype='f8')
            if np.isnan(a).all():s[k]=None
            elif a.ndim==1:s[k]=float(np.nanmean(a))
            else:s[k]=[float(np.nanmean(col)) if np.isfinite(col).any() else None for col in a.T]
        s['matched_source']=sum(r['config']==r['source_config'] for r in group)
        s['best_terms']=[r['active_terms'][0]['term'] for r in group]
        su[str(j)]=s
    save(p/'summary.json',su);print('verified',len(groups))
if __name__=='__main__':(verifyh if sys.argv[1]=='H' else verifyz)()
