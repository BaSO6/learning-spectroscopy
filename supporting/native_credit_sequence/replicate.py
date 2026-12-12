"""Predeclared replication for a one-nat semantic target and new test questions.
Original experiment remains unchanged. The extra C2 model is the original E.
"""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import torch
import run

ROOT=Path(__file__).resolve().parent
DEST=ROOT/'one_nat'; DEST.mkdir(exist_ok=True)
def freeze():
    prev=json.loads((ROOT/'frozen.json').read_text())
    arms=prev['arms'].copy()
    # M in cells = H T + 1 t0. Unit-norm Walsh features under uniform measure
    # preserve the objective in this uncentered output representation.
    c=1./prev['eta'];cost={}
    for name in prev['eligible']:
        cost[name]=float(np.mean([np.sum((np.asarray(rec['T'])-c*np.eye(7))**2)+np.sum(np.asarray(rec['intercept'])**2) for rec in prev['data'][name]['geometry']]))
    orig=arms['E'];arms['E']=min(cost,key=cost.get);arms['E_earlier']=orig
    spec={'arms':arms,'cost':cost,'eta':prev['eta'],'steps':prev['steps'],'c':c,'t':[0,64],
          'seeds':[13829,13831,13841,13859,13873,13877,13879,13883,13901,13903,13907,13913],
          'held_question_indices':[40,41,42,43], 'dev_question_indices':[12,13,14,15],
          'reason':'Positive target gain corresponds to one native log-odds unit per unit hidden credit after one ordinary policy update. All candidates use original development matrices, all E0 calibrations included in results.',
          'strict':'Unrestricted full-vocab generation after 64 fresh ordinary updates. Measure directions separately; strongest baseline paired across initializations, including previous E as an additional comparison.',
          'src':hashlib.sha256((ROOT/'run.py').read_bytes()).hexdigest(),'replicate_src':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'core':prev['core']}
    (DEST/'frozen.json').write_text(json.dumps(spec,indent=2));print(arms,flush=True)
def confirm():
    spec=json.loads((DEST/'frozen.json').read_text())
    assert spec['replicate_src']==hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    assert spec['src']==hashlib.sha256((ROOT/'run.py').read_bytes()).hexdigest()
    orig=run.composed
    def new_questions(seq):
        out=orig(seq)
        q=torch.where(seq[:,0]==run.b.AUDIT,seq[:,2],seq[:,0]);mask=(q>=84)&(q<88)
        if mask.any():
            n=q[mask]-84+40
            out[mask,0]=20+n%7
            col=torch.where(seq[mask,0]==run.b.AUDIT,3,1)
            out[torch.arange(len(q))[mask],col]=32+(n%7+n//7)%7
        return out
    run.composed=new_questions
    data={}
    for name in dict.fromkeys(spec['arms'].values()):
        data[name]={}
        for seed in spec['seeds']:
            m=run.train(seed,name,spec['steps'])
            obs=run.evaluate(m,seed,True,spec['t'],spec['eta']);data[name][seed]=obs
            print(name,seed,*[run.summarize(obs,t) for t in spec['t']],flush=True)
        (DEST/'results.json').write_text(json.dumps(data,separators=(',',':')))
    import verify
    # Verification checks the original training implementation and recomputes every ID.
    verify.ROOT=DEST
    (DEST/'run.py').symlink_to('../run.py') if not (DEST/'run.py').exists() else None
    verify.main()
if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze()
    else:confirm()
