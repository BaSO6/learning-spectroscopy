import hashlib,json
from pathlib import Path
import numpy as np
import torch
from run import fixture,new_model,MODES,HERE
from forward import prefix,query,sham_slots
from prepare import features,softmax


@torch.inference_mode()
def main():
    torch.set_num_threads(1);torch.set_float32_matmul_precision("highest")
    prediction=json.loads((HERE/"transfer_prediction.json").read_text())
    old=HERE.parent/"budget_confirmation"
    specs=json.loads((old/"sealed_manifest.json").read_text())["truth"]
    allrows=[]
    dest=HERE/"transfer_arrays";dest.mkdir(exist_ok=True)
    fixture.SEED=18973031
    modes=["00","01","10","11","targetK","targetV","targetKV","shamK","shamV","shamKV"]
    for row in specs:
        uid=row["endpoint"]; cfg=dict(mode=row["mode"],spans=[3],window=7,phase=1)
        net=new_model(cfg).eval()
        path=old/"checkpoints"/f"{uid}.pt"
        state=torch.load(path,map_location="cpu",weights_only=True)
        net.load_state_dict(state["model"])
        panel=[]; gold=[]; zs={k:[] for k in modes}
        for i,n in enumerate((60,61,62,102,103,104)):
            for j,d in enumerate((5,16)):
                r=1+int(i%2==j)
                a=fixture.fixture(n,d)[0].reshape(2,3,48,n+2,4)[:,:,:r].copy()
                gold.extend(np.stack((a[0,:,:,n-d-2,2],a[1,:,:,n-d-1,2])).transpose(2,0,1))
                xx=torch.as_tensor(a.reshape(-1,n+2,4),device="cuda")
                x=sum(m(xx[:,:,k]) for k,m in enumerate(net.embed))
                target=torch.tensor([n-d-2]*(3*r)+[n-d-1]*(3*r),device=x.device)
                sham,_=sham_slots(xx,target,True,7,1)
                caches={s:prefix(net,x,s) for s in (0,1)}
                for key in modes:
                    z,_,_=query(net,x,caches[MODES[key][0]],(7,1),key,target,sham)
                    zs[key].append(z.cpu().numpy().reshape(2,3,r,16).transpose(2,0,1,3))
                panel.extend([[n,d,t] for t in range(r)])
        probs=softmax(np.stack([np.concatenate(zs[k]) for k in modes]).astype(float))
        np.savez_compressed(dest/f"{uid}.npz",prob=probs,panel=panel,gold=gold,modes=modes)
        pc=dict(zip(modes,np.take_along_axis(probs,np.broadcast_to(np.array(gold)[None,...,None],probs.shape[:-1]+(1,)),-1).mean((1,2,3,4)).tolist()))
        grid={k:features(probs[j],np.array(panel))[0][0] for j,k in enumerate(modes)}
        dist=lambda a,b:np.abs(grid[a]-grid[b]).mean(0)
        actual=pc["targetKV"]
        allrows.append(dict(uid=uid,seed=row["seed"],trained=row["mode"],calls=1080,correct=pc,
            rank_hit=pc["targetKV"]>pc["targetK"]>pc["targetV"],target_beats_sham=actual>pc["shamKV"],
            S_round_attenuated=bool(dist("10","11")[0]<dist("00","01")[0]),
            S_targetK_beats_V=bool(dist("targetK","00")[0]<dist("targetV","00")[0]),
            mae_gain=abs(np.clip(pc["11"]+prediction["gain"],0,1)-actual),mae_no_gain=abs(pc["11"]-actual),
            frozen_weight_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    (HERE/"transfer.json").write_text(json.dumps(allrows,indent=2))


if __name__=="__main__":main()
