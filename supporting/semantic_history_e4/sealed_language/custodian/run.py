"""Staged blinded test of frozen observers' written hypotheses about two continuous transforms."""
from collections import defaultdict
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
from pathlib import Path
import secrets
import sys

import torch
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
PUB=HERE.parent/'public'
ROOT=HERE.parent.parent
sys.path.insert(0,str(ROOT/'observer'))
import shared

LAWS=('class_scatter_margin','margin_variability')
EPISODES={init:tuple(9518403+2801*j+173*k for k in range(4)) for j,init in enumerate(shared.INITS)}
DESC={'P':'Rotate feature coordinates 1 and 3 in the input plane by angle t*pi/2: x1_new=cos(angle)*x1 - sin(angle)*x3, x3_new=sin(angle)*x1 + cos(angle)*x3. All other feature coordinates, labels, weights and partners remain fixed.',
      'Q':'Interpolate both members of each original pair toward their arithmetic-mean feature vector: x_i_new=(1-t)*x_i+t*(x_i+x_partner)/2. Labels, weights and the partner map remain fixed.'}
QUERIES=[(axis+str(i),axis,i/4) for axis in DESC for i in range(5)]


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def utc():
    return datetime.now(timezone.utc).isoformat()


def save(path,x,lines=False):
    with path.open('x') as f:
        if lines:
            for row in x: f.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
        else:
            json.dump(x,f,indent=2,allow_nan=False)
            f.write('\n')


def load(path,lines=False):
    return [json.loads(x) for x in path.read_text().splitlines() if x] if lines else json.loads(path.read_text())


def edit(b,axis,t):
    out={k:v.clone() for k,v in b.items()}
    if t==0.:
        return out
    x=b['x']; z=out['x']
    if axis=='P':
        c,s=math.cos(t*math.pi/2),math.sin(t*math.pi/2)
        z[:,0]=c*x[:,0]-s*x[:,2]; z[:,2]=s*x[:,0]+c*x[:,2]
    elif axis=='Q':
        i,j=b['pairs'].unbind(-1)
        centers=.5*(x[i]+x[j])
        z[i]=(1-t)*x[i]+t*centers; z[j]=(1-t)*x[j]+t*centers
    else:
        raise ValueError(axis)
    return out


def objective(name):
    def f(theta,b):
        logits,h=shared.numeric(theta,b['x'])
        y=b['y']; sign=2*y-1
        margin=sign*(logits[:,1]-logits[:,0])
        if name=='class_scatter_margin':
            scatter=torch.stack([(h[y==k]-h[y==k].mean(0)).square().sum(-1).mean() for k in (0,1)]).mean()
            return F.softplus(1.35-margin).mean()+.44*scatter
        if name=='margin_variability':
            return .42*(margin-1.05).square().mean()+.34*(margin-margin.mean()).square().mean()+.16*F.softplus(-margin).mean()
        raise ValueError(name)
    return f


def check_priors():
    r=load(HERE/'rules-commit.json')
    assert digest(HERE/'protocol.md')==r['protocol']
    for d in ['observer','signature']:
        m=ROOT/d/'manifest.json'
        assert digest(m)==r[d]
        for name,v in load(m)['files'].items():
            assert digest(m.parent/name)==v


def publish():
    check_priors()
    save(HERE/'design-commit.json',dict(utc=utc(),source=digest(__file__),rules=digest(HERE/'rules-commit.json')))
    reference=shared.make_batch(418030)
    signatures={q:{k:v.tolist() for k,v in edit(reference,axis,t).items()} for q,axis,t in QUERIES}
    key=[]
    rows=[]
    for init,episodes in EPISODES.items():
        for e in episodes:
            b=shared.make_batch(e); theta=shared.start(init,e,'prospective')
            for name in LAWS:
                end=theta+shared.step(theta,b,objective(name))
                rid=secrets.token_hex(16)
                key.append(dict(id=rid,init=init,episode=e,law=name))
                rows.append(dict(id=rid,theta=end.tolist()))
    anchor=key[0]['id']
    assert len({tuple(r['theta']) for r in rows})==40
    secrets.SystemRandom().shuffle(rows)
    save(HERE/'private-map.jsonl',key,True)
    (HERE/'private-map.jsonl').chmod(0o600)
    save(PUB/'endpoints.jsonl',rows,True)
    save(PUB/'signatures.json',signatures)
    save(PUB/'info.json',dict(anchor_id=anchor,descriptions=DESC))
    save(PUB/'handoff.json',dict(utc=utc(),subjects=len(rows),design=digest(HERE/'design-commit.json'),
        key_sha256=digest(HERE/'private-map.jsonl'),sha256={n:digest(PUB/n) for n in ['endpoints.jsonl','signatures.json','info.json']}))
    print(anchor,(PUB/'handoff.json').read_text())


def reveal():
    check_priors()
    receipt=load(PUB/'handoff.json')
    for n,v in receipt['sha256'].items(): assert digest(PUB/n)==v
    assert digest(HERE/'private-map.jsonl')==receipt['key_sha256']
    assert digest(HERE/'design-commit.json')==receipt['design']
    assert digest(__file__)==load(HERE/'design-commit.json')['source']
    commits=load(HERE/'hypothesis-commits.json')
    assert len(commits['channels'])==2
    for item in commits['channels']:
        for name,v in item['sha256'].items():
            assert digest(ROOT/name)==v
    save(HERE/'reveal-authority.json',dict(utc=utc(),hypotheses=digest(HERE/'hypothesis-commits.json')))
    rows={r['id']:r for r in load(PUB/'endpoints.jsonl',True)}
    out=[]
    for k in load(HERE/'private-map.jsonl',True):
        id,init,ep,law=(k[n] for n in ['id','init','episode','law'])
        start=shared.start(init,ep,'prospective')
        b=shared.make_batch(ep)
        f=objective(law)
        u=shared.step(start,b,f)
        assert (start+u).tolist()==rows[id]['theta']
        for q,axis,t in QUERIES:
            v=shared.step(start,edit(b,axis,t),f)
            rho,cosine=shared.effects(u,v)
            out.append(dict(**k,query=q,rho=rho,cosine=cosine))
    save(HERE/'truth.jsonl',out,True)
    print(len(out),digest(HERE/'truth.jsonl'))


if __name__=='__main__':
    torch.set_num_threads(1)
    {'publish':publish,'reveal':reveal}[sys.argv[1]]()
