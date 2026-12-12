"""Prospective fresh intervention audit at eight actions unavailable in corpus design."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

import curves as cs

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(cs.DATA))
import model

NEW=(cs.GRID[:-1]+cs.GRID[1:])/2


def sample(d,arm,counts):
    n=len(d["seed"]); truth=[]; er=0.; ez=0.
    for k in range(0,n,96):
        rows=list(zip(*[d[key][k:k+96].tolist() for key in ("seed","episode","family","task")]))
        with torch.no_grad():
            batch=model.sample_state(rows)
            th,m,hist=model.states(batch,arm,counts)
            response=model.responses(th,m,batch,torch.tensor(np.r_[cs.GRID,NEW],dtype=th.dtype)).numpy()
        ez=max(ez,float(np.max(np.abs(hist[:,-1].numpy()-d["z"][k:k+len(rows)]))))
        er=max(er,float(np.max(np.abs(response[:,:9]-d["curve"][k:k+len(rows)]))))
        truth.append(response[:,9:])
    assert ez<.0001 and er<.00001,(ez,er)
    return np.concatenate(truth),dict(max_replayed_z_error=ez,max_replayed_curve_error=er)


def pred2(d,dp):
    seen=d["curve"][:,cs.EVEN].astype(float)
    z=cs.features(d["z"],dp["zmu"],dp["zsd"])-dp["xmu"]
    blind=(z@dp["weights"]).reshape(seen.shape)+dp["ref"]
    test_queries=NEW
    edge=(test_queries>=0).astype(int)
    weight=test_queries-np.array([-1.,0.])[edge]
    return dict(no_endpoint=cs.interp(np.repeat(dp["ref"][None],len(seen),axis=0),test_queries),
                endpoint=cs.interp(blind,test_queries),
                three_point_linear=seen[:,2*edge]*(1-weight[None,:,None])+seen[:,2*(edge+1)]*weight[None,:,None],
                three_point_dictionary=cs.interp(cs.fit_basis(seen,dp["eig"][:,:2],[0,2,4]),test_queries))


def measure(d,pred,truth,floor,pairs):
    err={k:cs.scaled(v,truth,floor) for k,v in pred.items()}
    return dict(n=len(truth),target_rms=float(np.sqrt(np.mean(truth**2))),
                normalized_mse={k:cs.ci(d,v) for k,v in err.items()},
                rmse={k:float(np.sqrt(np.mean((v-truth)**2))) for k,v in pred.items()},
                improvements={f"{k}_over_{b}":cs.ci(d,err[b]-err[k],.025) for k,b in pairs})


def run(counts):
    torch.set_num_threads(1)
    seal=json.loads((ROOT/"fresh-seal.json").read_text())
    for n,h in seal.items():assert cs.sha(ROOT/n)==h,n
    test=cs.mat("test"); prev=json.loads((ROOT/"results.json").read_text())
    out={};raw={}
    for arm in cs.ARMS:
        with np.load(ROOT/"dictionary.npz") as models:
            dp={k.split("_",1)[1]:models[k] for k in models.files if k.startswith(arm+"_")}
        d=cs.pick(test,cs.groups(test,arm)&(test["family"]>=2)&(test["task"]==2))
        truth,validation=sample(d,arm,counts)
        for key in ("seed","episode","family","task"):raw[arm+"_"+key]=d[key]
        raw[arm+"_truth"]=truth
        q=pred2(d,dp)
        two=measure(d,q,truth,dp["floor"],[("endpoint","no_endpoint"),("three_point_dictionary","three_point_linear")])
        partition=prev["arms"][arm]["structure"]
        confirm=np.isin(d["seed"],partition["confirm_seeds"])&np.isin(d["episode"],partition["confirm_episodes"])
        dd=cs.pick(d,confirm);yy=dd["curve"][:,cs.EVEN]
        bases=dict(known_2=dp["eig"][:,:2],known_3=dp["eig"][:,:3],
                   augmented_3=np.column_stack((dp["eig"][:,:2],partition["atoms"]["pooled"])))
        qq={name:cs.interp(cs.fit_basis(yy,b,np.arange(5)),NEW) for name,b in bases.items()}
        three=measure(dd,qq,truth[confirm],dp["floor"],[("augmented_3","known_2"),("augmented_3","known_3")])
        out[arm]=dict(curves=two,structure=three,replay=validation)
    return out,raw


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("counts",help="JSON array of 96 committed sample multiplicities extracted from the frozen Q artifact")
    p.add_argument("--verify",action="store_true")
    args=p.parse_args()
    count=np.asarray(json.loads(Path(args.counts).read_text()))
    assert count.shape==(96,) and int(count.sum())==96 and np.all(count==count.astype(int)) and min(count)>=0
    out,raw=run(torch.as_tensor(count,dtype=torch.float32))
    if args.verify:
        assert out==json.loads((ROOT/"fresh-results.json").read_text())
        with np.load(ROOT/"fresh-interventions.npz") as saved:
            for k in raw:assert np.array_equal(saved[k],raw[k])
    else:
        cs.save(ROOT/"fresh-results.json",out)
        np.savez_compressed(ROOT/"fresh-interventions.npz",actions=NEW,**raw)
    print(out["C"])
