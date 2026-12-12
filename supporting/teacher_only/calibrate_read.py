import sys
from readout import *
from analyze import intervals,twosided,hit
C=ROOT/'calibration'
def rules():
    reg=[r for r in registry() if r['split']=='dev' and r['arm'] in ('teacher','null')]
    ls={k:v for h in HOSTS for k,v in load(ROOT/h/'dev_labels.json').items()};ff=prepare(reg);rules={}
    for arch in ARCHS:
        def feature(r):return np.array(ff[r['id']]['dev']['curve'])
        items=[r for r in reg if r['arch']==arch];base={s:np.mean([feature(r) for r in items if r['arm']=='null' and r['seed']==s],0) for s in set(r['seed'] for r in items)}
        a=[r for r in items if r['arm']=='teacher']
        rules[arch]=dict(raw=load(ROOT/'predictions/centroids.json')['teacher_'+arch],
                         calibrated=[np.mean([feature(r)-base[r['seed']] for r in a if ls[r['id']]==label],0).tolist() for label in (0,1)])
    path=C/'rule.json'
    if path.exists():raise FileExistsError(path)
    write(path,dict(rules=rules,utc=timestamp(),protocol=sha(C/'protocol.txt'),program=sha(Path(__file__))))
def predict():
    cal=load(C/'rule.json');assert cal['protocol']==sha(C/'protocol.txt') and cal['program']==sha(Path(__file__))
    out={};bases={}
    for h in HOSTS:
        p=C/h;reg=load(p/'registry.json');ij=identifiers(load(p/'far.json'))
        assert len(reg)==72
        for r in reg:
            name=r['id'];s=r['seed']
            if (h,s) not in bases:bases[h,s]=scores(p/'readouts'/f'base_{s}.npz',ij)
            v,a,_=scores(p/'readouts'/(name+'.npz'),ij);b,ba,_=bases[h,s]
            out[name]=dict(**r,host=h,v=(v-b).tolist(),acc=a.tolist(),base_acc=ba.tolist())
    for r in out.values():
        if r['arm']=='reference':continue
        ref=[x['v'] for x in out.values() if x['arm']=='reference' and x['seed']==r['seed'] and x['arch']==r['arch']]
        assert len(ref)==2;c=np.mean(ref,axis=0);v=np.array(r['v'])
        r['adjusted']=(v-c).tolist()
        for tag,x in [('raw',v),('calibrated',v-c)]:r[tag]=classify(x,np.array(cal['rules'][r['arch']][tag]))
    if (C/'seal.json').exists():raise FileExistsError(C/'seal.json')
    write(C/'blind.json',out);write(C/'seal.json',dict(utc=timestamp(),blind=sha(C/'blind.json'),rules=sha(C/'rule.json')))
    print('Frozen',len(out))
def reveal():
    assert load(C/'seal.json')['blind']==sha(C/'blind.json')
    if not (C/'reveal.json').exists():write(C/'reveal.json',dict(utc=timestamp(),seal=sha(C/'seal.json')))
    key={k:v for h in HOSTS for k,v in load(C/h/'private/key.json').items()}
    out=load(C/'blind.json');res={}
    for arm in ('teacher','sham'):
        d={}
        for arch in ARCHS:
            rr=[v for v in out.values() if v['arm']==arm and v['arch']==arch];g={};blocks=sorted(set(x['seed'] for x in rr))
            for tag in ('raw','calibrated'):
                stats={}
                for f in ('last','all'):
                    acc=[np.mean([hit(v[tag][f],key[v['id']]) for v in rr if v['seed']==s]) for s in blocks];p=twosided(np.array(acc)-.5)
                    stats[f]=dict(correct=sum(v[tag][f]==key[v['id']] for v in rr),n=len(rr),acc=float(np.mean(acc)),p=p,ci=intervals(acc),blocks=acc)
                g[tag]=stats
            state=[np.array(x['v']) for x in rr];contrast=np.mean([v for v,r in zip(state,rr) if key[r['id']]==1],0)-np.mean([v for v,r in zip(state,rr) if key[r['id']]==0],0)
            g['contrast']=contrast.tolist();g['task']=[float(np.mean([x['acc'][-1] for x in rr if key[x['id']]==i])) for i in (0,1)]
            g['base_acc']=float(np.mean([x['base_acc'][-1] for x in rr]))
            for f in ('all','last'):
                diff=np.array(g['calibrated'][f]['blocks'])-g['raw'][f]['blocks'];g['cal_gain_'+f]=[float(np.mean(diff)),*intervals(diff)]
            d[arch]=g
        for tag in ('raw','calibrated'):
            gains=[np.array(d[k][tag]['all']['blocks'])-d[k][tag]['last']['blocks'] for k in ARCHS]
            diff=gains[0]-gains[1]
            d[tag+'_four_minus_last_loop']=[float(gains[0].mean()),*intervals(gains[0])]
            d[tag+'_depth_interaction']=[float(diff.mean()),*intervals(diff)]
        res[arm]=d
    primary=res['teacher']['loop']['calibrated']['last'];null=res['sham']['loop']['calibrated']['last']
    res['passes']=bool(primary['p']<=.05 and primary['acc']>.5 and np.mean(res['teacher']['loop']['contrast'])>0 and null['p']>.05)
    write(C/'results.json',res)
    for arm in ('teacher','sham'):
        print(arm,[(k,z,[(res[arm][k][z][f]['correct'],res[arm][k][z][f]['p']) for f in ('last','all')]) for k in ARCHS for z in ('raw','calibrated')])
if __name__=='__main__':{'rules':rules,'predict':predict,'reveal':reveal}[sys.argv[1]]()
