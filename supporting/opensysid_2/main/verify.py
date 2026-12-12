"""Verify paired-bank integrity, held-out splits and genuine equal-weight hard-example SFT."""
import hashlib
import json
import numpy as np
import torch
from model import HERE,OBS_X,OBS_Y,core,prepare
from export import check_design,digest

def main():
    count=check_design()
    root=HERE.parents[1]
    for file in ("dev-seal.json","test-seal.json"):
        assert all(digest(HERE/k)==v for k,v in json.loads((HERE/file).read_text()).items())
    def load(name):
        with np.load(HERE/name) as archive:
            return {k:archive[k] for k in archive}
    dev,val,test=[load(x+".npz") for x in ("train","valid","test")]
    pub=np.load(HERE/"test-public.npz")
    assert set(pub.files)=={"id","z","z24","history","arm","actions"}
    for k in pub: assert np.array_equal(pub[k],test[k])
    rows={}
    for part,d in (("train",dev),("valid",val),("test",test)):
        n=len(d["id"])
        rows[part]=n
        assert len(np.unique(d["id"]))==n
        assert np.allclose(d["z"],d["history"][:,-1]) and np.allclose(d["z"],d["z24"][:,:8])
        amap={}
        for i in range(n):
            key=tuple(int(d[k][i]) for k in ("seed","episode","family","task"))
            amap.setdefault(key,{})[str(d["arm"][i])]=i
        for v in amap.values():
            a=v["A"]
            assert set(v)=={"A","B","C"}
            for ix in v.values():
                assert np.array_equal(d["curve"][a],d["curve_ref"][ix])
                assert np.array_equal(d["beta"][a],d["beta"][ix])
        if part!="test":
            assert set(d["family"])==set(d["task"])=={0,1}
    assert set(test["family"])=={0,1,2,3} and set(test["task"])=={0,1,2}
    for k in ("seed","episode","id"):
        assert not (set(dev[k])&set(val[k]) | set(dev[k])&set(test[k]) | set(val[k])&set(test[k]))
    sel=(test["family"]>=2)&(test["task"]==2)
    assert int(sel.sum())==576
    # Rebuild actual SFT via physical repetitions of each correct (x,y), with ordinary unweighted CE autograd.
    theta0=torch.stack([core.initial(381000+i,98000000+i) for i in range(8)])
    idx=torch.arange(96).repeat_interleave(count.long())
    true=theta0.clone()
    for _ in range(4):
        true=true.detach().requires_grad_()
        x,y=OBS_X[idx],OBS_Y[idx]
        h=(x@true[:,:24].reshape(-1,4,6).transpose(1,2)+true[:,None,24:28]).tanh()
        margin=(h*true[:,None,28:]).sum(-1)
        ce=torch.nn.functional.binary_cross_entropy_with_logits(margin,y.expand_as(margin),reduction="none").mean(1).sum()
        true=true-.28*torch.autograd.grad(ce,true)[0]
    diff=float((prepare(theta0,"C",count)-true.detach()).abs().max())
    assert diff<2e-6 and count.sum()==96
    output=dict(rows=rows,triple_holdout_rows_including_arms=int(sel.sum()),max_prep_difference=diff,
                strict_split_keys=["seed","episode","id"],public_fields=pub.files,
                A_reference_immutable_across_arms=True)
    (HERE/"verification.json").write_text(json.dumps(output,indent=2))
    print(output)

if __name__=="__main__":
    main()
