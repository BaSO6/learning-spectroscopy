from collections import defaultdict
import hashlib,json
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
def sm(z):
    t=np.exp(z-z.max(-1,keepdims=True));return t/t.sum(-1,keepdims=True)
def lower(p,q):
    ix=np.argsort(-p,axis=-1,kind='stable')[...,:5];jx=np.argsort(-q,axis=-1,kind='stable')[...,:5]
    pv=np.take_along_axis(p,ix,-1);qv=np.take_along_axis(q,jx,-1)
    def direction(a,i,b,j):
        eq=i[...,None]==j[...,None,:];cap=np.maximum(0,np.minimum(b[...,-1],1-b.sum(-1)))
        bound=np.where(eq.any(-1),(eq*b[...,None,:]).sum(-1),cap[...,None])
        return np.maximum(a-bound,0).sum(-1)
    return np.maximum(direction(pv,ix,qv,jx),direction(qv,jx,pv,ix))
def simplex(y):
    # Probability-space additive baseline, projected when needed.
    u=np.sort(y,axis=-1)[...,::-1];v=(np.cumsum(u,axis=-1)-1)/np.arange(1,y.shape[-1]+1)
    last=(u>v).sum(-1,keepdims=True)-1
    return np.maximum(0,y-np.take_along_axis(v,last,-1))
def e1():
    results=[]
    for stage in ('dev','forecast'):
        for f in sorted((HERE/stage).glob('*.npz')):
            with np.load(f) as z:
                # cell, spatial mode, round, term, query, edit, replicate, head and dimensions
                a=z['terms'].astype(float).reshape(6,4,3,6,2,3,2,-1)
                own=np.stack((a[:,:,:,:,0,1]-a[:,:,:,:,0,0],a[:,:,:,:,1,2]-a[:,:,:,:,1,0]),4)
                rms=np.sqrt(np.mean(own**2,axis=(0,4,5,6)))
                # Signed projections onto direct joint vector, sum over K,V,product = 1
                inner=(own[:,:,:,:3]*own[:,:,:,3:4]).mean((0,4,5,6))
                share=inner/np.maximum(1e-20,(rms[:,:,3:4]**2))
                assert np.max(np.abs(share.sum(-1)-1))<2e-5
                results.append(dict(uid=f.stem,stage=stage,rms=rms.tolist(),share=share.tolist(),qa=z['errors'].max((0,1)).tolist()))
    return dict(mode=['none','prefix','query','both'],terms=['routing','content','interaction','direct','feedback','total'],
               n=len(results),rms=np.mean([x['rms'] for x in results],0).tolist(),
               share=np.mean([x['share'] for x in results],0).tolist(),qa=np.max([x['qa'] for x in results],0).tolist(),
               checkpoints=results)
def e2():
    seal=json.loads((HERE/'predictions/seal.json').read_text());results=[]
    for f in sorted((HERE/'truth').glob('*.npz')):
        pred=HERE/'predictions'/f.name
        assert hashlib.sha256(pred.read_bytes()).hexdigest()==seal['files'][f.name]
        with np.load(f) as t:
            target=t['z'][:,None];targets=np.repeat(t['gold'],2,axis=0);seed=int(t['seed'])
        with np.load(pred) as s:z=s['z']
        p,q=sm(z),sm(target)
        tv=np.abs(p-q).sum(-1)/2
        ix=targets[:,None,:,None]; pg=np.take_along_axis(p,ix,-1);qg=np.take_along_axis(q,ix,-1)
        def edits(z):
            t=z-z[...,:1]; t=t.reshape(len(z),z.shape[1],2,3,2,16)
            return np.stack([t[:,:,0,1]-t[:,:,0,0],t[:,:,1,2]-t[:,:,1,0]],2)
        ev=edits(z)-edits(target)
        results.append(dict(uid=f.stem,seed=seed,tv=tv.mean((0,2)).tolist(),gold_mae=np.abs(pg-qg).mean((0,2,3)).tolist(),
                            signed_gold_bias=(pg-qg).mean((0,2,3)).tolist(),log_odds_rmse=np.sqrt(np.mean(ev[...,1:]**2,axis=(0,2,3,4))).tolist(),
                            tv_by_alpha=tv.reshape(6,2,5,12).mean((0,3)).tolist()))
    return dict(models=['no change','single K+V logits','Jacobian exact three terms','Jacobian without product','development scaled Jacobian'],
                coefficient=seal['coefficient'],checkpoints=results,
                **{k:np.mean([r[k] for r in results],0).tolist() for k in ('tv','gold_mae','signed_gold_bias','log_odds_rmse','tv_by_alpha')})
def ouro():
    results=[]
    for f in sorted((HERE/'ouro').glob('*.npz')):
        with np.load(f) as obs:z=obs['logits'].astype(float);err=float(obs['qa'][0])
        p=sm(z);responses=[lower(p[:,:,0],p[:,:,1]),np.abs(p[:,:,1]-p[:,:,0]).sum(-1)/2]
        summary=[]
        for s in responses:
            summary.append([float(np.mean(np.abs(s[:,1]-s[:,0]))),float(np.mean(np.abs(s[:,3]-s[:,2]))),
                            float(np.mean(np.abs(s[:,3]-(s[:,2]+s[:,1]-s[:,0]))))])
        expected=[p[:,2],simplex(p[:,1]+p[:,2]-p[:,0]),sm(z[:,1]+z[:,2]-z[:,0])]
        errs=[np.abs(t-p[:,3]).sum(-1).mean()/2 for t in expected]
        results.append(dict(uid=f.stem,edit=summary,whole_prob=errs,baseline_tv_error=err))
    return dict(edit_tracks=['top5 lower','full'],edit_fields=['round change | no space','round change | query blocks / spatial forecast error','additive forecast error'],
                full_models=['spatial only','additive probability simplex','additive logits'],checkpoints=results,
                mean_edit=np.mean([r['edit'] for r in results],0).tolist(),mean_full=np.mean([r['whole_prob'] for r in results],0).tolist())
def terminal():
    rows=[]
    for f in sorted((HERE/'ouro_terminal').glob('*.npz')):
        with np.load(f) as z:
            e=z['tv']; pg=z['correct'];mae=np.abs(pg[:,:,:5]-pg[:,:,5:6]).mean((0,1,3))
            e_edit=z['edit_rmse'].mean((0,1))
        checks=json.loads(f.with_suffix('.json').read_text())
        rows.append(dict(uid=f.stem,tv=e.mean((0,1,3)).tolist(),gold_mae=mae.tolist(),edit=e_edit.tolist(),
                         audit=[max(row[k] for row in checks if row[k] is not None) for k in ('baseline','intervention','head')]))
    assert len(rows)==6
    return dict(checkpoints=rows,**{k:np.mean([r[k] for r in rows],0).tolist() for k in ('tv','gold_mae','edit')},
                audit=np.max([r['audit'] for r in rows],0).tolist())
if __name__=='__main__':
    import sys
    for n in sys.argv[1:]:
        obj=globals()[n]();(HERE/(n+'.json')).write_text(json.dumps(obj,indent=2))
        print(n,{k:v for k,v in obj.items() if k not in ('checkpoints','rms','share')})
