"""Check the batched HVP propagation against centered finite differences on development data."""
import torch
import numpy as np
import causal as c

torch.set_num_threads(1)
model=c.core.make_model(c.INITS[0])
saved=torch.load(c.E2/f"checkpoint-{c.INITS[0]}.pt",weights_only=True)
start=saved["base"]
_,_,mid=c.initial(model,start,c.DIRECTION[0])
directions=c.basis(mid,c.INITS[0])[:3]
mid={k:p.double() for k,p in mid.items()}
banks=c.batches(c.DIRECTION[0])[:8]
pred,semantic,_=c.tangent(model,mid,directions,banks)
dv=c.batched_vectors(directions,mid)
errors=[]; semantic_errors=[]
eps=1e-4
for j in range(len(directions)):
    ends=[{k:p+sign*eps*dv[k][j]/2 for k,p in mid.items()} for sign in (-1,1)]
    for data in banks:
        ends=[c.trajectory.suffix_step(model,p,data) for p in ends]
    fd=(c.packed(ends[1])-c.packed(ends[0])).numpy()/eps
    with torch.no_grad():
        sem=(c.odds(model,ends[1])-c.odds(model,ends[0])).numpy()/eps
    errors.append(float(np.linalg.norm(fd-pred[8][j])/np.linalg.norm(fd)))
    semantic_errors.append(float(np.max(np.abs(sem-semantic[8][j]))))
if max(errors)>1e-6 or max(semantic_errors)>1e-6:
    raise ValueError("Finite-difference check failed")
c.write("math_check.json",{"passed":True,"epsilon":eps,"development_seed":c.DIRECTION[0],
        "steps":8,"parameter_relative_errors":errors,"semantic_absolute_errors":semantic_errors})
print("Development finite differences verified",max(errors),max(semantic_errors))
