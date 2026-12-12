import argparse,json
from pathlib import Path
import numpy as np
import torch
from cards import Cards,TEST
from run import H,save_json
def check(r):
    sp=json.loads((r.cli.out/'freeze.json').read_text());rows={}
    for arm in dict.fromkeys(sp['arms'].values()):
        start=torch.load(r.cli.out/(arm+'.pt'),map_location='cuda',weights_only=True)
        with torch.no_grad():r.param.copy_(start)
        checks=[]
        for reg in ['yes','true']:
            g=r.base_g(TEST[0],reg)
            for sign in [0,1,-1]:
                with torch.no_grad():r.param.copy_(start)
                if sign:
                    step=(r.H[:,-1]@g/8).view_as(r.param)
                    with torch.no_grad():r.param.add_(step,alpha=sp['lr']*sign)
                tagged=[]; pairs=[]
                a,b=TEST[1][0]
                p=[r.query((a,b),i,'task',reg) for i in range(8)]
                q=[s.replace(f'equal {a*b}?',f'equal {a*b+1}?') for s in p]
                y,n=(r.y,r.n) if reg=='yes' else (r.ids(' True')[0],r.ids(' False')[0])
                with torch.no_grad():
                    for assertions,truth in [(p,True),(q,False)]:
                        L=r.last(assertions)
                        tagged.append(float((L.argmax(1)==(y if truth else n)).float().mean()))
                        pairs.append(float(((L[:,y]-L[:,n])*(1 if truth else -1)>0).float().mean()))
                checks.append({'action':reg,'credit_sign':sign,'untagged_math':r.ordinary(TEST[1]),
                    'tagged_math_generated':float(np.mean(tagged)),'tagged_math_pair':float(np.mean(pairs))})
        rows[arm]=checks;save_json(r.cli.out/'ordinary.json',rows)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--model',default='/personal_fast_storage/research/loop_reverse_eng/models/Ouro-1.4B');p.add_argument('--out',type=Path,default=Path('cardrun'))
    a=p.parse_args();torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;r=Cards(a);r.setup();check(r)
