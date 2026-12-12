"""Freeze predictions using anonymized endpoint probabilities and labeled development seeds."""
from pathlib import Path
import hashlib,json,time
import numpy as np
from tasks import states
ROOT=Path(__file__).resolve().parent
HOSTS=('huawei','zenith')
ARMS=('teacher','independent','explicit','selection','null','shuffled')
ARCHS=('loop','untied')
def load(p):return json.loads(p.read_text())
def write(p,obj):p.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def timestamp():return time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())
def registry():
    return [dict(r,host=h) for h in HOSTS for r in load(ROOT/h/'registry.json')]
def identifiers(qs):
    f=np.array([states(q)[2] for q in qs])
    # Each pair shares first axis, the intermediate X bit and full final state.
    low=f[:,None]+np.array([0,8,16,24])[None,:]
    return low+4,low
def scores(path,ij):
    with np.load(path) as d:
        lp=d['logp'];ix=np.arange(len(lp))[:,None];j,k=ij
        byq=(lp[ix,:,j]-lp[ix,:,k]).mean(1)
        acc=d['correct'].mean(0);valid=d['valid'].mean(0)
    return byq.mean(0,dtype='f8'),acc,valid
def prepare(reg,include_near=False):
    cache={};rows={}
    for h in HOSTS:
        for ss in ('far','dev','near'):cache[h,ss]=identifiers(load(ROOT/h/(ss+'.json')))
    for r in reg:
        path=ROOT/r['host']/'readouts';features={}
        for split in ([r['split'],'near'] if include_near else [r['split']]):
            bk=(r['host'],r['seed'],r['base'],split)
            if bk not in cache:cache[bk]=scores(path/f'{r["base"]}_{r["seed"]}_{split}.npz',cache[r['host'],split])
            ref,ba,_=cache[bk];x,a,v=scores(path/f'{r["id"]}_{split}.npz',cache[r['host'],split])
            features[split]=dict(curve=(x-ref).tolist(),accuracy=a.tolist(),base_acc=ba.tolist(),valid=v.tolist())
        rows[r['id']]=features
    return rows
def classify(x,c):
    out={}
    for tag,columns in [('last',[3]),('all',[0,1,2,3])]:
        distance=((x[columns]-c[:,columns])**2).sum(1)
        out[tag]=int(np.argmin(distance)) if abs(distance[0]-distance[1])>1e-12 else -1
    return out
def main():
    pred=ROOT/'predictions';pred.mkdir(exist_ok=True)
    sealfile=pred/'seal.json'
    if sealfile.exists():raise SystemExit('Existing seal: use a fresh output directory for a new run.')
    reg=registry();assert len(reg)==384
    labs={k:v for h in HOSTS for k,v in load(ROOT/h/'dev_labels.json').items()}
    assert len(labs)==96
    ft=prepare(reg);cent={};out={}
    for a in ARMS:
        for arch in ARCHS:
            group=[r for r in reg if r['arch']==arch and r['arm']==a]
            dev=[r for r in group if r['split']=='dev'];test=[r for r in group if r['split']=='far']
            c=np.array([np.mean([ft[r['id']]['dev']['curve'] for r in dev if labs[r['id']]==k],axis=0) for k in (0,1)])
            cent[a+'_'+arch]=c.tolist()
            for r in test:
                x=np.array(ft[r['id']]['far']['curve']);out[r['id']]=dict(**classify(x,c),curve=x.tolist())
    write(pred/'centroids.json',cent);write(pred/'blind.json',out)
    manifest={str(f.relative_to(ROOT)):sha(f) for f in [ROOT/'protocol.txt',ROOT/'experiment.py',ROOT/'readout.py',pred/'centroids.json',pred/'blind.json']+[ROOT/h/n for h in HOSTS for n in ['dev_labels.json','registry.json','dev.json','far.json']]}
    write(sealfile,dict(utc=timestamp(),predictions=len(out),sha256=manifest))
    print('FROZEN',len(out),sha(pred/'blind.json'),flush=True)
if __name__=='__main__':main()
