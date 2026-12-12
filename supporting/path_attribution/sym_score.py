from evaluate import *
from symmetric import SROOT,SSEED
def records(stage,truth=False):
    rows=[]
    for h in HOSTS:
        p=SROOT/stage/h;key=load(p/'private/key.json') if truth else {}
        for r in load(p/'registry.json'):
            z=dict(**r,host=h,obs=load(p/'public'/(r['id']+'.json')))
            if truth:z.update(key[r['id']])
            rows.append(z)
    return rows
def effect(rr,arch,cond):
    b=banked(rr);ss=sorted(set(v['seed'] for v in rr))
    return np.array([[[ymeas(b[seed,arch,route,s,cond])-ymeas(b[seed,arch,route,s,'intact']) for s in (0,1)] for route in PATHS] for seed in ss]).mean(2)
def freeze_rule():
    p=SROOT/'forecast';p.mkdir(exist_ok=True,parents=True)
    if (p/'seal.json').exists():raise FileExistsError('already sealed')
    rows=records('dev',True);assert len(rows)==192
    write(p/'rules.json',fit(rows))
    fc={arch+'_'+cond:effect(rows,arch,cond).mean(0).tolist() for arch,cond in product(ARCH,('prompt','internal'))}
    write(p/'changes.json',fc)
    files=['symmetric/protocol.txt','symmetric.py','sym_score.py','scoring.py','evaluate.py','train.py','core.py','symmetric/forecast/rules.json','symmetric/forecast/changes.json','forecast/rules.json']+[f'symmetric/banks/{s}.{ext}' for s,ext in [('dev','json'),('test','json'),('match','json'),('dev','npy'),('test','npy')]]
    write(p/'seal.json',dict(utc=now(),files={f:sha(ROOT/f) for f in files}))
    print('sealed symmetric forecast',fc['loop_prompt'])
def freeze_decisions():
    p=SROOT/'decisions';p.mkdir(exist_ok=True,parents=True)
    if (p/'seal.json').exists():raise FileExistsError('already sealed')
    s=load(SROOT/'forecast/seal.json');assert all(sha(ROOT/f)==v for f,v in s['files'].items())
    r=records('test');assert len(r)==288
    for lab,path in [('new',SROOT/'forecast/rules.json'),('original',ROOT/'forecast/rules.json')]:
        f=load(path);out={v['id']:predict(f,v['arch'],v['obs']) for v in r}
        write(p/(lab+'.json'),out)
    write(p/'seal.json',dict(utc=now(),new=sha(p/'new.json'),original=sha(p/'original.json'),rules=sha(SROOT/'forecast/seal.json')))
    print('sealed',len(r),'single-endpoint decisions for each rule')
def reveal():
    p=SROOT/'decisions';c=load(p/'seal.json');assert all(sha(p/(k+'.json'))==c[k] for k in ['new','original'])
    if not (p/'reveal.json').exists():write(p/'reveal.json',dict(utc=now(),seal=sha(p/'seal.json')))
    rr=records('test',True);out={};ss=sorted(set(v['seed'] for v in rr));assert len(ss)==12
    for lab in ['new','original']:
        pred=load(p/(lab+'.json'));out[lab]={}
        for arch,cond in product(ARCH,['intact','prompt','internal']):
            out[lab][arch+'_'+cond]=score(pred,[x for x in rr if x['arch']==arch and x['condition']==cond],FEATURES)
    f=load(SROOT/'forecast/changes.json');fc={}
    for arch,cond in product(ARCH,['prompt','internal']):
        name=arch+'_'+cond;val=effect(rr,arch,cond);hat=np.array(f[name])
        for j,metric in enumerate(NAMES):
            obs=val[:,:,j];dif=obs[:,1]-obs[:,0];ph=hat[1,j]-hat[0,j]
            gain=mean((obs-hat[:,j].mean())**2)-mean((obs-hat[:,j])**2)
            fc[name+'_'+metric]=dict(pred=hat[:,j].tolist(),obs=obs.mean(0).tolist(),delta=mean(dif),interval=ci(dif),p=perm(dif),
              pred_delta=float(ph),mse_gain=gain,passed=bool(ph*mean(dif)>0 and perm(dif)<=.05 and gain>0))
    match=matching(rr);intact=[v for v in rr if v['condition']=='intact']
    cap={a+'_'+r:mean([v['obs']['acc'][-1] for v in intact if v['arch']==a and v['route']==r]) for a,r in product(ARCH,PATHS)}
    sub=out['new']['loop_intact']['multi'];bal=all(v['acc']['equivalent'] and v['y']['equivalent'] for v in match)
    gains=[np.array(out['new'][a+'_intact']['multi']['by_seed'])-out['new'][a+'_intact']['last']['by_seed'] for a in ARCH]
    res=dict(classification=out,forecast=fc,match=match,caps=cap,balance=bal,detection=bool(sub['acc']>.5 and sub['p']<=.05),depth=[dict(mean=mean(v),ci=ci(v)) for v in [*gains,gains[0]-gains[1]]])
    write(SROOT/'results.json',res);print(bal,sub,fc['loop_prompt_prompt_MI'])
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=['rules','predict','reveal']);v=ap.parse_args().action
    {'rules':freeze_rule,'predict':freeze_decisions,'reveal':reveal}[v]()
