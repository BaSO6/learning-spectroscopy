"""Recompute all reported scores from raw trajectories and twelve parameter-block reductions."""
import csv
import json
from pathlib import Path
import numpy as np
from protocol import ROOT, DATA, ARMS, METHODS, ETA, features, design, inputs, uniforms, load, save, sha

LABEL={'untouched':'未准备','task_only':'纯任务准备','structured':'结构化准备'}
METHOD_LABEL={'recovered':'恢复规律','linear':'线性信用','no_history':'去掉历史','zero':'维持起点',
              'independent':'恢复规律，独立随机种子','true_independent':'真实规律，独立随机种子',
              'independent_matched':'恢复规律与真值，同一第二种子'}
NAMES=['recovered','linear','no_history','zero','independent','true_independent','independent_matched']
TASKS=['乘法','减法','和的补数']

def write_csv(name, rows):
    with (ROOT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def metric(a,b):
    a,b=np.asarray(a).flatten(),np.asarray(b).flatten()
    sq=np.sum((b-a)**2)
    return dict(r2=float(1-sq/np.sum((a-a.mean())**2)),rel=float(np.sqrt(sq/(a@a))),
                rmse=float(np.sqrt(sq/len(a))))

def from_parts(blocks):
    truth,pred,error=np.sum(np.asarray(blocks),axis=0)
    return (float(np.sqrt(error/truth)),
            float((truth+pred-error)/(2*np.sqrt(truth*pred))) if pred>0 else None)

def expected_credit(z,c):
    r,u=z.T
    return c[0]+c[1]*r+c[2]*u+c[3]*r*u+c[4]*np.sin(1.7*r)+c[5]*np.cos(1.5*u)+c[6]*np.tanh(1.6*(r-u))

def verify_trace(trace,ep,alt=False):
    assert len(trace['steps'])==16
    assert len(trace['output_start'])==32
    for t,s in enumerate(trace['steps']):
        assert s['t']==t+1 and len(s['state_sha'])==64
        assert np.array_equal(inputs(design(ep,t,'test'),s['actions']),s['z'])
        assert np.shape(s['probabilities'])==(4,2) and np.all((np.array(s['probabilities'])>0)&(np.array(s['probabilities'])<=1))

def calculate():
    key=load(DATA/'private'/'key.json')
    commit=load(DATA/'commit.json')
    assert sha(DATA/'private'/'key.json')==commit['key_sha256']
    for name,checksum in commit['sources'].items():
        path=ROOT/name if (ROOT/name).exists() else ROOT.parent/name
        assert sha(path)==checksum, name
    receipt=load(DATA/'laws_frozen.json')
    traj,params,credits,rows_law=[],[],[],[]
    summaries={}
    for arm in ARMS:
        frozen=DATA/'frozen'/f'{arm}.json'
        src=DATA/'public'/f'{arm}.json'
        fit=load(frozen)
        assert sha(frozen)==receipt[arm] and sha(src)==fit['support_sha']
        info=load(src)
        assert len(info['single'])==24 and len(info['pair'])==8
        x=np.vstack([np.asarray(rec['k'])@np.asarray(rec['features']) for rec in fit['calibration']])
        y=np.concatenate([rec[0]['response'] for rec in info['single']])
        scales=np.linalg.norm(x,axis=0)
        xx=x/scales
        assert np.allclose(np.linalg.solve(xx.T@xx+1e-8*np.eye(10),xx.T@y)/scales,fit['fit'])
        b=np.asarray(fit['fit'])
        c=b/(1-fit['momentum'])
        c_lin=np.asarray(fit['linear'])/(1-fit['momentum'])
        rows_law.append(dict(arm=arm,momentum=fit['momentum'],**dict(zip(
            ['intercept','r','u','r2','ru','u2','r3','r2u','ru2','u3'],c))))
        curves={n:[dict(true=[],pred=[],sums=[],incr=[],match=[],tok=[]) for _ in range(16)] for n in NAMES}
        a_true=[];a_fit=[];a_lin=[]
        for ep in range(3):
            score=load(DATA/'scores'/arm/f'{ep}.json')
            assert score['key_sha']==commit['key_sha256'] and fit['start']==score['true_trace']['start']
            assert sum(score['sizes'])==score['active'] and len(score['sizes'])==12
            pred_receipt=load(DATA/'predictions'/arm/f'{ep}_receipt.json')
            pred={}
            for n in METHODS:
                path=DATA/'predictions'/arm/f'{ep}_{n}.json'
                assert sha(path)==pred_receipt[n]
                pred[n]=load(path)
            truth=score['true_trace']
            alt=score['independent_truth']
            for tr in [truth,alt,*pred.values()]:
                verify_trace(tr,ep)
                assert tr['output_start']==truth['output_start'] and tr['start']==fit['start']
            grid=score['credit_grid']
            gt=np.asarray(grid['true'])
            gp=np.asarray(grid['pred'])
            assert np.allclose(gt,expected_credit(np.array(grid['x']),key['c']))
            assert np.allclose(gp,features(grid['x'])@c)
            for t,rec in enumerate(truth['steps']):
                z=np.asarray(rec['z'])
                true_a=np.asarray(rec['effective_credit'])/(1-key['momentum'])
                assert np.allclose(true_a,expected_credit(z,key['c']))
                est=features(z)@c
                lin=features(z)[:,:3]@c_lin
                a_true.extend(true_a);a_fit.extend(est);a_lin.extend(lin)
                for i in range(len(z)):
                    credits.append(dict(arm=arm,episode=ep+1,step=t+1,sample=i+1,r=z[i][0],u=z[i][1],
                                        true=true_a[i],recovered=est[i],linear=lin[i]))
                for n in NAMES:
                    base=alt['steps'][t] if n=='independent_matched' else rec
                    target=np.array(base['response'])
                    if n=='zero':
                        pp=np.zeros_like(target)
                        matches=None
                    else:
                        recp=(alt if n=='true_independent' else pred['independent' if n=='independent_matched' else n])['steps'][t]
                        pp=np.array(recp['response'])
                        matches=np.array(recp['actions'])==np.array(base['actions'])
                    blocks=score['blocks'][t][n]
                    d=np.array(blocks['displacement'])
                    inc=blocks.get('increment')
                    par,cos=from_parts(d)
                    instant=from_parts(inc)[0] if inc is not None else None
                    bucket=curves[n][t]
                    bucket['true'].extend(target);bucket['pred'].extend(pp);bucket['sums'].extend(d)
                    if inc is not None:
                        bucket['incr'].extend(inc)
                    if matches is not None:
                        bucket['match'].extend(matches.all(axis=1));bucket['tok'].extend(matches.flatten())
                    traj.append(dict(arm=arm,task=TASKS[ep],step=t+1,method=n,output_r2=metric(target,pp)['r2'],
                                     output_rel=metric(target,pp)['rel'],displacement_rel=par,displacement_cos=cos,
                                     update_rel=instant,action_matches=int(matches.all(axis=1).sum()) if matches is not None else None))
        pooled={}
        for n,buckets in curves.items():
            seq=[]
            for t,q in enumerate(buckets):
                m=metric(q['true'],q['pred'])
                err,cos=from_parts(q['sums'])
                incr=from_parts(q['incr'])[0] if q['incr'] else None
                seq.append(dict(step=t+1,**m,displacement=err,cos=cos,update=incr))
            pooled[n]=dict(curve=seq, actions=sum(sum(q['match']) for q in buckets).item() if buckets[0]['match'] else None,
                           tokens=sum(sum(q['tok']) for q in buckets).item() if buckets[0]['tok'] else None)
        summaries[arm]=dict(active=score['active'],start=fit['start'],rank=fit['rank'],momentum=fit['momentum'],
                            credit=metric(a_true,a_fit),linear_credit=metric(a_true,a_lin),grid=metric(gt,gp),
                            grid_linear=metric(gt,features(grid['x'])[:,:3]@c_lin),methods=pooled)
    write_csv('trajectory_metrics.csv',traj)
    write_csv('heldout_credit.csv',credits)
    write_csv('recovered_laws.csv',rows_law)
    out=dict(true_momentum=key['momentum'],true_coefficients=key['c'],arms=summaries)
    save(ROOT/'summary.json',out)
    return out

if __name__=='__main__':
    result=calculate()
    for arm,s in result['arms'].items():
        print(arm,s['credit'],s['momentum'],s['methods']['recovered']['curve'][-1])
