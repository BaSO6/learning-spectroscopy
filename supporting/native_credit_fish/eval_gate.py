from pathlib import Path
import json,numpy as np
D=Path(__file__).resolve().parent
gate=json.loads((D/'gain_gate.json').read_text()); detail={}
for seed in gate['dev']:
    hi=json.loads((D/f'gain_dev{seed}.json').read_text()); lo=json.loads((D/f'gain_lower{seed}.json').read_text())
    prior=json.loads((D/f'gain_prior{seed}.json').read_text())
    lines=[]
    for n,options in hi.items():
        v=options|lo[n]
        for rho,rec in v.items():
            if rho=='None':continue
            s=rec['stats']; rs=rec['native']
            geom=s['target']/225.
            loss=geom+prior[n][rho]/(.045*15)**2
            lines.append(dict(board=n,rho=float(rho),score=loss,geom=geom,acc=np.mean([r['greedy'] for r in rs]),normal=np.mean([r['ordinary'] for r in rs])))
    base=min([r for r in lines if r['rho']==.5],key=lambda r:r['score']);opt=min(lines,key=lambda r:r['score'])
    detail[seed]=dict(matched_baseline=base,expanded=opt)
dx={k:[r['expanded'][k]-r['matched_baseline'][k] for r in detail.values()] for k in ('geom','acc','normal')}
passed=bool(np.mean(dx['geom'])<0 and np.mean(dx['acc'])>=.01 and min(dx['acc'])>=-.01 and min(dx['normal'])>=-.01)
out=dict(detail=detail,differences=dx,promote=passed)
print(json.dumps(out,indent=2));(D/'gain_decision.json').write_text(json.dumps(out,indent=2))
