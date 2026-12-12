"""Read-only replay of the revealed language trial, independently stepping torch.optim.SGD."""
from collections import defaultdict
import numpy as np
import torch
from torch.nn import functional as F
from run import HERE, PUB, LAWS, QUERIES, EPISODES, objective, edit, check_priors, shared, load, save, digest


def cast(batch):
    return {k:(v.double() if v.dtype.is_floating_point else v) for k,v in batch.items()}


def train(origin,b,f):
    state=torch.nn.Parameter(origin.clone())
    opt=torch.optim.SGD([state],lr=.35)
    f(state,b).backward()
    opt.step()
    return state.detach()-origin


def main():
    check_priors()
    assert (HERE/'reveal-authority.json').exists() and (HERE/'truth.jsonl').exists()
    by_id={r['id']:r['theta'] for r in load(PUB/'endpoints.jsonl',True)}
    g=defaultdict(list)
    for r in load(HERE/'truth.jsonl',True): g[r['id']].append(r)
    assert len(g)==40 and sum(map(len,g.values()))==400
    errors=np.zeros(3); norm=[]
    for id,rows in g.items():
        a=rows[0]; theta=shared.start(a['init'],a['episode'],'prospective').double()
        b=cast(shared.make_batch(a['episode']))
        f=objective(a['law']); u=train(theta,b,f)
        norm.append(float(u.norm()))
        enderr=(theta+u-torch.tensor(by_id[id],dtype=torch.double)).abs().max().item()
        rows={r['query']:r for r in rows}
        for query,p,t in QUERIES:
            v=train(theta,edit(b,p,t),f)
            rho=float((v-u).norm()/(u.norm()+1e-8)); cosine=float(F.cosine_similarity(u,v,dim=0,eps=1e-8).clamp(-1,1))
            r=rows[query]; errors=np.maximum(errors,[enderr,abs(rho-r['rho']),abs(cosine-r['cosine'])])
    assert errors.max()<1.e-5
    save(HERE/'verification.json',dict(n=400,max_factual_endpoint_abs_error=errors[0],
         max_rho_abs_error=errors[1],max_cosine_abs_error=errors[2],min_factual_norm=min(norm),
         formal_truth_sha256=digest(HERE/'truth.jsonl')))


if __name__=='__main__':
    torch.set_num_threads(1)
    main()
