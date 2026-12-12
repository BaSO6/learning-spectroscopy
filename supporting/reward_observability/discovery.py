"""Public algorithm. No trainer imports, private labels, far post probabilities, or reward values."""
from pathlib import Path
import json,time,hashlib,itertools
import numpy as np
from tasks import features,indices,pairs,save,END
def load(p):return json.loads(p.read_text())
def event(p,**kw):
    with p.open('a') as f:f.write(json.dumps(dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**kw))+'\n')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def obs(p,name,ss):return np.load(p/'records'/f'{name}_{ss}.npz')
def diff(arr,idx):
    i=np.arange(len(arr))[:,None];return (arr[i,:,idx[:,:,0]]-arr[i,:,idx[:,:,1]]).astype('f4')
def hfeatures(p,r,ss):
    q=load(p/(ss+'.json'));ij=np.array([[indices(a)] for a in q])
    a=obs(p,r['run'],ss)['logp']; b=obs(p,'base_'+str(r['seed']),ss)['logp']
    return diff(a-b,ij)[:,0].mean(0)
def hfreeze():
    p=Path('H');out=p/'predictions';out.mkdir(exist_ok=True)
    regs=load(p/'registry.json');labs=load(p/'dev_labels.json');cal={};pred={}
    for arch in ['loop','untied']:
        dev=[r for r in regs if r['split']=='dev' and r['arch']==arch]
        cent=np.array([np.mean([hfeatures(p,r,'dev') for r in dev if labs[r['run']]==j],axis=0) for j in [0,1]])
        cal[arch]=cent.tolist()
        for r in regs:
            if r['arch']!=arch or r['split']!='far':continue
            # The endpoint response is the input to a blind classifier; its reward label stays hidden.
            x=hfeatures(p,r,'far')
            def assign(v):
                dist=((cent[:,v]-x[v])**2).sum(-1)
                return -1 if np.isclose(dist[0],dist[1],rtol=0,atol=1e-12) else int(np.argmin(dist))
            pred[r['run']]=dict(last=assign([-1]),all=assign([0,1,2,3]),first=assign([0]),curve=x.tolist())
    save(out/'centroids.json',cal);save(out/'blind.json',pred)
    event(out/'freeze.jsonl',sha256=sha(out/'blind.json'),protocol=sha(Path('protocol.txt')))
def allpairs():
    return np.concatenate([np.array(list(itertools.combinations(np.flatnonzero(END==f),2))) for f in range(4)])
def design(qs,all_finals=False):
    feat=np.stack([features(q)[1] for q in qs]);ids=(np.broadcast_to(allpairs(),(len(qs),112,2)) if all_finals else np.stack([pairs(q) for q in qs]))
    i=np.arange(len(qs))[:,None];x=feat[i,ids[:,:,0]]-feat[i,ids[:,:,1]]
    return x.reshape(-1,feat.shape[-1]).astype('f8'),ids
def omp(x,y):
    # Joint support across four depths, coefficients fitted separately by least squares.
    g=x.T@x;h=x.T@y;den=np.sqrt(g.diagonal().clip(1));b=np.zeros_like(h);terms=[];one=None
    for j in range(4):
        proj=np.linalg.norm(h-g@b,axis=1)/den
        if terms:proj[terms]=0
        i=int(proj.argmax())
        if proj[i]<1e-7:break
        terms.append(i);b[terms]=np.linalg.lstsq(g[np.ix_(terms,terms)],h[terms],rcond=1e-8)[0]
        if j==0:one=b.copy()
    if one is None:one=b.copy()
    return b,one,terms
def zfreeze():
    p=Path('Z');out=p/'predictions';out.mkdir(exist_ok=True)
    reg=load(p/'registry.json');dr=[r for r in reg if r['split']=='dev'];te=[r for r in reg if r['split']=='far']
    qs={s:load(p/(s+'.json')) for s in ('dev','anchor','far')}
    dd,ii=design(qs['dev']);xa,ia=design(qs['anchor']);xf,ff=design(qs['far'],True)
    names=features(qs['dev'][0])[0];fits=[];readmodels={}
    for r in dr:
        delta=obs(p,r['run'],'dev')['logp']-obs(p,'base_'+str(r['seed']),'dev')['logp']
        y=diff(delta,ii).reshape(-1,4);b,one,terms=omp(dd,y);fits.append((b,one))
        readmodels[r['run']]=[dict(term=names[j],coef=b[j].round(5).tolist()) for j in terms]
    save(out/'dev_models.json',readmodels); forecast_info={}
    candidates=np.stack([(xa@b).astype('f4') for b,_ in fits])
    for r in te:
        base='base_'+str(r['seed'])
        y=diff(obs(p,r['run'],'anchor')['logp']-obs(p,base,'anchor')['logp'],ia).reshape(-1,4)
        closest=int(((candidates-y)**2).mean((1,2)).argmin());b,one=fits[closest]
        shape=(len(xf)//112,112,4);pred=(xf@b).reshape(shape).astype('f4')
        challenger=(xf@one).reshape(shape).astype('f4')
        rp=np.mean(y,axis=0);baseline=diff(obs(p,base,'far')['logp'],ff)
        risk=np.abs(pred[:,:,-1]-challenger[:,:,-1]);stress=np.argsort(risk.max(1))[-12:]
        path=out/(r['run']+'.npz')
        np.savez_compressed(path,delta=pred,final_odds=baseline+pred,mean_null=rp,
                            base_odds=baseline,depth_gain=pred[:,:,-1]-pred[:,:,0],challenger=challenger,
                            risky_questions=stress,risky_pairs=risk[stress].argmax(1))
        forecast_info[r['run']]=dict(source=dr[closest]['run'],sha256=sha(path))
    save(out/'manifest.json',forecast_info);event(out/'freeze.jsonl',manifest=sha(out/'manifest.json'),models=sha(out/'dev_models.json'),protocol=sha(Path('protocol.txt')))
if __name__=='__main__':
    import sys
    (hfreeze if sys.argv[1]=='H' else zfreeze)()
