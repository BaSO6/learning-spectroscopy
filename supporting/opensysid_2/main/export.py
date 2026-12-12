"""Generate development banks, then test observations and a separate key, after design freeze."""
import argparse
import hashlib
import itertools
import json
import numpy as np
import torch
from model import HERE,PROBES,ACTIONS,core,states,responses,checks,sample_state,logits
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

BANKS={"train":(315000,94_000_000,10,12,2,2),"valid":(317000,94_200_000,6,8,2,2),
       "test":(381000,98_000_000,8,12,4,3)}
FIELDS=("z","history","z24","theta","memory","curve","curve_ref","accuracy","ce","native_nll","beta")
PUBLIC=("id","z","z24","history","arm","actions")


def check_design():
    frozen=json.loads((HERE/"design-seal.json").read_text())
    assert all(digest(HERE.parents[1]/k)==v for k,v in frozen.items())
    return torch.tensor(json.loads((HERE/"design.json").read_text())["frequencies"]).float()


def ordered_rows(part):
    i0,e0,ni,ne,nf,nt=BANKS[part]
    return list(itertools.product(range(i0,i0+ni),range(e0,e0+ne),range(nf),range(nt)))


def export(split):
    counts=check_design()
    rows=ordered_rows(split)
    chunks={s:[] for s in FIELDS}
    ids=[]
    draw=[]
    for j in range(0,len(rows),80):
        batch=rows[j:j+80]
        state=sample_state(batch)
        for arm in ("A","B","C"):
            theta,m,hist=states(state,arm,counts,True)
            curve=responses(theta,m,state)
            if arm=="A":ref=curve
            acc,ce,sem=checks(theta,state)
            values=dict(z=hist[:,-1],history=hist,z24=logits(theta,core.old.probes()[:24]),theta=theta,memory=m,
                        curve=curve,curve_ref=ref,accuracy=acc,ce=ce,native_nll=sem,beta=state[2])
            for key,v in values.items():
                chunks[key].append(v.detach().numpy())
            for b in batch:
                # IDs are opaque to the reader and are never used as numerical inputs.
                ids.append(hashlib.sha256(repr((split,b,arm,53839071)).encode()).hexdigest()[:20])
                draw.append((*b,arm))
    order=np.random.default_rng(86632).permutation(len(ids))
    out={k:np.concatenate(v,axis=0)[order] for k,v in chunks.items()}
    for i,k in enumerate(("seed","episode","family","task","arm")):
        out[k]=np.array([b[i] for b in draw])[order]
    out.update(id=np.array(ids)[order],actions=ACTIONS.numpy())
    np.savez_compressed(HERE/f"{split}.npz",**out)
    if split=="test":
        np.savez_compressed(HERE/"test-public.npz",**{k:out[k] for k in PUBLIC})
    print(split,len(ids),flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=["dev","test"])
    a=p.parse_args()
    with torch.no_grad():
        if a.stage=="dev":
            export("train")
            export("valid")
            lst=["train.npz","valid.npz","design-seal.json"]
            (HERE/"dev-seal.json").write_text(json.dumps({k:digest(HERE/k) for k in lst},indent=2))
        else:
            manifest=json.loads((HERE/"dev-seal.json").read_text())
            assert all(digest(HERE/k)==v for k,v in manifest.items())
            export("test")
            lst=["test-public.npz","test.npz","dev-seal.json"]
            (HERE/"test-seal.json").write_text(json.dumps({k:digest(HERE/k) for k in lst},indent=2))


if __name__=="__main__":
    main()
