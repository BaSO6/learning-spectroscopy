"""Post-seal ancillary measurements, paired by trajectory, checkpoint and training seed."""
from collections import defaultdict
from pathlib import Path
import json,sys
import numpy as np
from prepare import softmax,HERE
sys.path.insert(0,str(HERE.parent/"active_budget_builder/source"))
import fixture


def main():
    rows=json.loads((HERE/"interventions.json").read_text()); details=[]; fixture.SEED=98732019
    for r in rows:
        uid=r["meta"]["uid"]
        with np.load(HERE/"arrays"/(uid+".npz")) as f:
            modes=f["models"].tolist();z=f["logits"].astype(float);h=f["hidden"].astype(float);panel=f["panel"]
        p=softmax(z); z-=z.mean(-1,keepdims=True)
        gold=[]
        for n,d,t in panel:
            x=fixture.fixture(int(n),int(d))[0].reshape(2,3,48,n+2,4)[:,:,t]
            gold.append(np.stack((x[0,:,n-d-2,2],x[1,:,n-d-1,2])))
        gold=np.stack(gold)
        correct=np.take_along_axis(p,np.broadcast_to(gold[None,...,None],p.shape[:-1]+(1,)),axis=-1).mean((1,2,3,4))
        align={}
        for name,a in (("hidden",h),("logits",z)):
            edit=a[:,:,:,1:]-a[:,:,:,:1]
            first=edit[modes.index("10")]-edit[modes.index("00")]
            second=edit[modes.index("01")]-edit[modes.index("00")]
            stat=[]
            for i in (0,1):
                u=np.stack([first[:,0,i],first[:,1,1-i]],axis=1)
                v=np.stack([second[:,0,i],second[:,1,1-i]],axis=1)
                cosine=float((u*v).sum()/max(1e-24,np.sqrt((u*u).sum()*(v*v).sum())))
                stat.append(cosine)
            align[name]=stat
        details.append(dict(meta=r["meta"],signed_cosine=align,probability_correct=dict(zip(modes,correct.tolist()))))
    training=defaultdict(list)
    for r in rows:
        if r["meta"]["seed"] in (64019,71023,83047):
            t="".join(map(str,r["meta"]["trained"]))
            training[t].append(dict(seed=r["meta"]["seed"],S_full=r["summary"]["interaction_abs"][2][0],
                 S_top5=r["summary"]["interaction_abs"][0][0],C_full=r["summary"]["interaction_abs"][2][1]))
    result=dict(details=details,matched_training=training,
        mean_correct={k:float(np.mean([d["probability_correct"][k] for d in details])) for k in modes},
        cosine={k:np.mean([d["signed_cosine"][k] for d in details],axis=0).tolist() for k in ("hidden","logits")})
    (HERE/"diagnostics.json").write_text(json.dumps(result,indent=2))


if __name__=="__main__":main()
