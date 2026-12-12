"""Train paired public mechanisms and export each model response exactly once."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "active_budget_builder/source"))
from position_builder import new_model
from reference.cases import training
import fixture

SEEDS = {64019:(6,0), 71023:(7,1), 83047:(8,2)}


def make_plan():
    rows = []
    def append(stage, lengths, distances, trials):
        for n in lengths:
            for d in distances:
                rows.extend([stage,n,d,t] for t in trials(n))
    append("fit", range(38,46), (3,7,11,15,19), lambda n: range(32,37))
    append("supp", range(54,62), (5,), lambda n: range(2 if n in (54,55,56,59,61) else 1))
    for label, first in (("near",96),("far",164)):
        append(label, range(first,first+6), (5,32), lambda n: range(40,45))
    assert len(rows) == 333
    return rows


def inputs(rows):
    groups = {}
    for i,(stage,n,d,t) in enumerate(rows):
        groups.setdefault((stage,n,d),[]).append((i,t))
    batches = []
    hashes = []
    for (stage,n,d), pairs in groups.items():
        fixture.SEED = {"fit":27830113,"supp":27841879,"near":27856181,"far":27856181}[stage]
        bank,_ = fixture.fixture(n,d)
        bank = bank.reshape(2,3,48,n+2,4)
        idx, trials = zip(*pairs)
        selected = bank[:,:,list(trials)].transpose(2,0,1,3,4).copy().reshape(-1,n+2,4)
        hashes.extend(hashlib.sha256(row.astype("<i8").tobytes()).hexdigest() for row in selected)
        batches.append((list(idx),torch.as_tensor(selected,device="cuda")))
    assert len(set(hashes))==len(hashes)==1998
    return batches, hashes


def main(seed):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    (HERE/"restricted").mkdir(exist_ok=True)
    (HERE/"audit_only").mkdir(exist_ok=True)
    (HERE/"checkpoints").mkdir(exist_ok=True)
    rows = make_plan()
    batches, ledger = inputs(rows)
    (HERE/f"inputs_{seed}.json").write_text(json.dumps(dict(plan=rows,hashes=ledger)))
    w,p=SEEDS[seed]
    rng = np.random.default_rng(seed + 11500)
    samples = [tuple(torch.as_tensor(a,device="cuda") for a in training(rng,80)) for _ in range(640)]
    truth=[]
    for space, rounds in ((False,False),(False,True),(True,False),(True,True)):
        uid=hashlib.sha256(f"observability-v1-{seed}-{space}-{rounds}".encode()).hexdigest()[:12]
        config=dict(mode="mean" if space else "full",spans=[3],window=w,phase=p)
        truth.append(dict(uid=uid,seed=seed,space=space,rounds=rounds,geometry=[3,w,p] if space else None))
        torch.manual_seed(seed)
        net=new_model(config)
        if rounds:
            net.mode="mean_round"
        opt=torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.005,fused=True)
        for i,(x,y) in enumerate(samples):
            opt.param_groups[0]["lr"]=.0015*min(1.,(i+1)/20)*(.25+.75*(1+np.cos(np.pi*i/640))*.5)
            opt.zero_grad(set_to_none=True)
            loss=F.cross_entropy(net(x),y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
        torch.save(net.state_dict(),HERE/"checkpoints"/f"{uid}.pt")
        out=np.empty((333,2,3,16),dtype=np.float32)
        count=0
        net.eval()
        with (HERE/f"started_{uid}").open("x") as f:
            f.write("pre-evaluation commitment for 1998 inputs\n")
        with torch.inference_mode():
            for idx,xx in batches:
                out[idx]=net(xx).float().softmax(-1).cpu().numpy().reshape(-1,2,3,16)
                count+=len(xx)
        assert count==1998
        ids=np.argsort(-out,axis=-1,kind="stable")[...,:5]
        np.savez_compressed(HERE/"restricted"/f"{uid}.npz",ids=ids.astype("uint8"),prob=np.take_along_axis(out,ids,-1))
        np.savez_compressed(HERE/"audit_only"/f"{uid}.npz",prob=out)
        print(uid,count,flush=True)
    (HERE/f"truth_{seed}.json").write_text(json.dumps(truth))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("seed",choices=list(SEEDS),type=int)
    main(parser.parse_args().seed)
