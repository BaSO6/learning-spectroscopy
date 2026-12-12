import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import torch

from forward import MODES,prefix,query,sham_slots,location_map,pool

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/"active_budget_builder/source"))
from position_builder import new_model
import fixture


def catalog():
    models=[]
    for p in sorted((ROOT/"inverse_observability").glob("truth_*.json")):
        rows=json.loads(p.read_text())
        geometry=next(row["geometry"] for row in rows if row["geometry"])
        for row in rows:
            models.append(dict(uid=row["uid"],seed=row["seed"],trained=[int(row["space"]),int(row["rounds"])],
                               geometry=geometry,weight_dir="inverse_observability",
                               split="dev" if row["seed"] in (64019,71023) else "hold"))
    for row in json.loads((ROOT/"targeted_far_builder/sealed_manifest.json").read_text())["truth"]:
        if row["mode"]=="mean":
            models.append(dict(uid=row["endpoint"],seed=row["seed"],trained=[1,0],
                geometry=[3,row["window"],row["phase"]],weight_dir="targeted_far_builder",split="hold"))
    assert len(models)==18
    return models


def identity_report(a,b):
    rows=[]
    for (a0,v0,h0),(a1,v1,h1) in zip(a,b):
        content=((a0+a1)/2)@(v1-v0)
        route=(a1-a0)@((v0+v1)/2)
        err=(content+route-(h1-h0)).abs().max().item()
        assert err<8e-5,err
        flatten=lambda t:t.reshape(len(t),-1)
        rms=lambda t:flatten(t).square().mean(-1).sqrt()
        cosine=torch.nn.functional.cosine_similarity(flatten(content),flatten(route),dim=1,eps=1e-12)
        rows.append(torch.stack((rms(content),rms(route),rms(h1-h0),cosine,
                                ((a1-a0).abs().sum(-1)/2).mean((1,2)),torch.full_like(cosine,err)),1))
    return torch.stack(rows,1).cpu().numpy()


@torch.inference_mode()
def run(spec):
    out=HERE/"arrays"; out.mkdir(exist_ok=True)
    uid=spec["uid"]
    if (out/f"{uid}.npz").exists():
        return
    w,ph=spec["geometry"][1:]
    net=new_model(dict(mode="full",spans=[3],window=w,phase=ph)).eval()
    weight=ROOT/spec["weight_dir"]/"checkpoints"/f"{uid}.pt"
    state=torch.load(weight,map_location="cpu",weights_only=True)
    net.load_state_dict(state.get("model",state))
    fixture.SEED=98732019
    zs={key:[] for key in MODES}; hs={key:[] for key in MODES}
    decomp={k:[] for k in ("00","10","P0","Q0")}
    panel=[]; diversity=[]; matches=[]; gaps={}; hashes=[]
    for i,n in enumerate((54,55,56,96,97,98)):
        for j,d in enumerate((5,16)):
            reps=1+int(i%2==j)
            raw=fixture.fixture(n,d)[0].reshape(2,3,48,n+2,4)[:,:,:reps].copy()
            flat=raw.reshape(-1,n+2,4)
            hashes.extend(hashlib.sha256(row.astype("<i8").tobytes()).hexdigest() for row in flat)
            tokens=torch.as_tensor(flat,device="cuda")
            x=sum(m(tokens[:,:,k]) for k,m in enumerate(net.embed))
            target=torch.tensor([n-d-2]*(3*reps)+[n-d-1]*(3*reps),device="cuda")
            sham,rate=sham_slots(tokens,target,True,w,ph)
            matches.append([n,d,reps,*rate.tolist()])
            panel.extend([[n,d,t] for t in range(reps)])
            caches={k:prefix(net,x,k) for k in (0,1)}
            div=[]
            for ps in (0,1):
                _,owner,old,cnt,_=location_map(n+2,w,ph,x.device,True)
                for t in caches[ps]:
                    # Project into the old block means on the same prefix support.
                    old_slots=old[:-1]
                    residual=t-t.mean(0)
                    av=torch.stack([pool(v,owner[:-1],old_slots,cnt[:-1]) for v in residual])
                    div.extend([residual[:,:,:,old_slots].square().mean().sqrt().item(),
                                av[:,:,:,old_slots].square().mean().sqrt().item()])
            diversity.append(div)
            histories={}
            for key,args in MODES.items():
                z,h,history=query(net,x,caches[args[0]],(w,ph),key,target,sham)
                order=lambda a:a.cpu().numpy().reshape(2,3,reps,-1).transpose(2,0,1,3)
                zs[key].append(order(z)); hs[key].append(order(h))
                if key in ("00","01","10","11","P0","P1","Q0","Q1"):
                    histories[key]=history
                if i==j==0 and key in ("00","01","10","11"):
                    net.core.config["mode"]="mean" if args[0] else "full"
                    net.mode="mean_round" if args[2] else "full"
                    idx=torch.arange(0,len(tokens),reps,device="cuda")
                    native=net(tokens[idx])
                    delta=(native-z[idx]).abs().max().item()
                    assert delta<2e-4,(uid,key,delta)
                    gaps[key]=delta
            for a,b in (("00","01"),("10","11"),("P0","P1"),("Q0","Q1")):
                vals=identity_report(histories[a],histories[b])
                decomp[a].append(vals.reshape(2,3,reps,3,6).transpose(2,0,1,3,4))
    assert len(panel)==18 and len(set(hashes))==len(hashes)==108
    record=dict(panel=panel,models=list(MODES),logits=np.stack([np.concatenate(v) for v in zs.values()]),
                hidden=np.stack([np.concatenate(v) for v in hs.values()]),decomp=np.stack([np.concatenate(v) for v in decomp.values()]),
                diversity=diversity,matches=matches)
    np.savez_compressed(out/f"{uid}.npz",**record)
    (out/f"{uid}.json").write_text(json.dumps(dict(**spec,checks=gaps,calls=18*108+24,distinct=108,
                    input_hash=hashlib.sha256("".join(hashes).encode()).hexdigest(),
                    weight_sha256=hashlib.sha256(weight.read_bytes()).hexdigest())))
    print(uid,spec["split"],max(gaps.values()),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("split",choices=["dev","hold"]); args=p.parse_args()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    for spec in catalog():
        if spec["split"]==args.split:
            run(spec)
