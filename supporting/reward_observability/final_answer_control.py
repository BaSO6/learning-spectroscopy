"""Secondary readout added after primary unblinding; fit on development seeds only."""
from discovery import *
p=Path('H');reg=load(p/'registry.json');devlabs=load(p/'dev_labels.json');truth=load(p/'private'/'key.json')
out={}
for arch in ['loop','untied']:
    def f(r):
        name=r['run'];s=r['split'];base='base_'+str(r['seed'])
        return float(obs(p,name,s)['answer_correct'][:,-1].mean()-obs(p,base,s)['answer_correct'][:,-1].mean())
    rows=[r for r in reg if r['arch']==arch]
    cent=[float(np.mean([f(r) for r in rows if r['split']=='dev' and devlabs[r['run']]==j])) for j in (0,1)]
    pred={}
    for r in rows:
        if r['split']!='far':continue
        x=f(r);d=np.abs(np.array(cent)-x);pred[r['run']]=-1 if np.isclose(*d) else int(d.argmin())
    out[arch]=dict(dev_centroids=cent,correct=sum(v==truth[k] for k,v in pred.items()),abstain=sum(v<0 for v in pred.values()),n=len(pred))
save(p/'final_answer_only.json',out);print(out)
