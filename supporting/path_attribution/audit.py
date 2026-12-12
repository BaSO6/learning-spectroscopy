"""Check real candidate provenance and what each intervention preserved, without trusting trainer flags."""
from core import *
def countrows(x):return np.bincount(codes(x).ravel(),minlength=512)
def slot_assoc(q,y):
    # Excess probability over independent pairing, using 3 fixed prompt-symbol anchors.
    q=q[:,[6,2,3]]-48
    actual=np.mean(q[:,None,:]==y)
    independent=np.mean([np.dot(np.bincount(q[:,j],minlength=8)/len(q),np.bincount(y[:,:,j].ravel(),minlength=8)/y[:,:,j].size) for j in range(3)])
    return float(actual-independent)
def internal_assoc(y):
    g,n,_=y.shape;out=[]
    for j in (0,1):
        u=y[:,:,j];v=y[:,:,j+1];actual=(u==v).mean(1)
        hist1=np.stack([(u==k).sum(1) for k in range(8)],1)
        hist2=np.stack([(v==k).sum(1) for k in range(8)],1)
        independent=((hist1*hist2).sum(1)-actual*n)/(n*(n-1))
        out.append(np.mean(actual-independent))
    return float(np.mean(out))
def main(stage):
    detail=[];missing=[];worst=0;teacher_strength=[]
    for h in HOSTS:
        root=ROOT/stage/h;public=bank(load(ROOT/'banks'/(stage+'.json')))
        for seed in SEEDS[stage][h]:
            d=root/'private'/str(seed);pooldata=np.load(d/'pool.npz');q=pooldata['q'];pool=pooldata['pool'];g=len(q);external=pooldata['external'];internal=pooldata['internal']
            assert len(np.unique(q,axis=0))==g and np.all(external//16!=np.arange(g)[:,None])
            assert np.array_equal(np.sort(external.ravel()),np.arange(external.size))
            for s in (0,1):
                a=np.load(d/f's{s}_generation.npz');dr=a['direct'];assert dr.shape==(g,16)
                teacher_strength.append(dict(seed=seed,sign=s,y=reg_metrics(d/f'teacher_{s}_probe.npz',public[0])['y'][-1]))
                m=load(d/'matching.json')
                for arch in ARCH:
                    choice=next(z for z in m if z['arch']==arch and z['sign']==s);idx=choice['index'];alpha=choice['alpha'];assert alpha>=.125
                    if idx<len(ALPHAS):
                        source=a['source'][idx];shortlist=a['candidate_indices'];lot=a['choose'];raw=a['raw'][idx]
                    else:
                        b=np.load(d/f's{s}_{arch}_lottery{idx}.npz');source=b['source'];shortlist=b['candidate_indices'];lot=b['choose'];raw=b['raw']
                    gi=np.arange(g)[:,None,None];cand=pool[gi,shortlist];rank=(a['teacher_lp']-a['base_lp'])[gi,cand];top=np.take_along_axis(cand,rank.argmax(2)[...,None],2)[...,0]
                    first=cand[:,:,0];assert np.array_equal(np.where(lot<alpha,top,first),raw)
                    sc=pool[np.arange(g)[:,None],source];assert np.array_equal(hist(parts(dr)),hist(parts(sc)))
                    screen_changed=np.mean((lot<alpha)&(top!=first)&(sc==top));repair=np.mean(sc!=raw)
                    item=dict(seed=seed,arch=arch,sign=s,alpha=alpha,tries=choice['tried'],hit=choice['hit'],real_screen=float(screen_changed),repair=float(repair))
                    assert screen_changed>0
                    for route,seq in [('direct',dr),('screen',sc)]:
                        alld={}
                        for cond in CONDS:
                            f=np.load(d/f's{s}_{arch}_{route}_{cond}.npz');assert np.array_equal(f['prompts'],np.repeat(q,16,axis=0))
                            y=f['completions'].reshape(g,16,3)-48;assert y.min()>=0 and y.max()<8;alld[cond]=y
                            assert np.array_equal(hist(y),hist(parts(dr)))
                        i,p,t,both=[alld[k] for k in CONDS];assert np.array_equal(codes(i),seq)
                        assert np.array_equal(countrows(p),countrows(i))
                        assert np.array_equal(p,i.reshape(-1,3)[external]);assert np.array_equal(both,t.reshape(-1,3)[external])
                        assert np.array_equal(np.sort(i,axis=1),np.sort(t,axis=1))
                        assert np.array_equal(t,np.take_along_axis(i,internal.transpose(0,2,1),axis=1))
                        item[route]={k:[slot_assoc(q,v),internal_assoc(v)] for k,v in alld.items()}
                    detail.append(item)
    f=ROOT/('audit_'+stage+'.json')
    write(f,dict(teacher_strength=teacher_strength,pairs=len(detail),position_count_discrepancy=0,rows=detail))
    print(stage,'pairs',len(detail),'hit',sum(r['hit'] for r in detail),'min effective screening',min(r['real_screen'] for r in detail),'max repair',max(r['repair'] for r in detail))
if __name__=='__main__':
    import sys
    main(sys.argv[1])
