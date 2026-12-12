"""Open the sealed interventions, compare forecasts, and inspect supported causal paths."""
from pathlib import Path
import json,hashlib
import numpy as np
from prepare import softmax,features,HERE,TRACKS


def mean_abs(a):return np.abs(a).mean(0)


def edit_delta(x,metric):
    change=x[:,:,1:]-x[:,:,:1]
    magnitude=(np.abs(change).sum(-1)/2 if metric=="tv" else np.sqrt((change**2).mean(-1)))
    return np.array([(magnitude[:,0,0]+magnitude[:,1,1]).mean(),(magnitude[:,0,1]+magnitude[:,1,0]).mean()])


def main():
    fcs=HERE/"forecasts"; seal=json.loads((fcs/"sealed.json").read_text()); key=json.loads((HERE/"truth/key.json").read_text())
    assert hashlib.sha256((fcs/"sealed.json").read_bytes()).hexdigest()==(fcs/"sealed.sha256").read_text()
    rows=[]
    for fn in sorted((HERE/"arrays").glob("*.npz")):
        meta=json.loads(fn.with_suffix(".json").read_text())
        with np.load(fn) as f:
            modes=list(f["models"]);panel=f["panel"];z=f["logits"].astype(float); h=f["hidden"].astype(float)
            decomp=f["decomp"].mean((1,2,3)); diversity=f["diversity"].mean(0); matches=f["matches"]
        z-=z.mean(-1,keepdims=True)
        p=softmax(z); phi=np.stack([features(a,panel)[0] for a in p])
        resp={k:phi[i] for i,k in enumerate(modes)}; idx=modes.index
        dif=lambda a,b:resp[b]-resp[a]
        delta0=dif("00","01");delta1=dif("10","11");interaction=delta1-delta0
        raw={k:v.tolist() for k,v in resp.items()}
        main_stats={"interaction_signed":interaction.mean(1),"interaction_abs":np.abs(interaction).mean(1),
                    "round_no_space":np.abs(delta0).mean(1),"round_space":np.abs(delta1).mean(1),
                    "prefix_only":np.abs(dif("P0","P1")).mean(1),"query_only":np.abs(dif("Q0","Q1")).mean(1),
                    "interaction_wrong_sign_fraction":(interaction<0).mean(1)}
        for a,b,c,d,name in (("00","0K","0V","01","full"),("10","1K","1V","11","space")):
            for k,v in (("K",dif(a,b)),("V",dif(a,c)),("joint",dif(a,d)),("joint_minus_sum",dif(c,d)-dif(a,b))):
                main_stats[f"{name}_{k}"]=np.abs(v).mean(1)
        for loc in ("target","sham"):
            for part in ("K","V","KV"):
                gain=np.abs(resp["11"]-resp["00"])-np.abs(resp[loc+part]-resp["00"])
                main_stats[loc+part+"_repair_gain"]=gain.mean(1)
        layer={}
        for name,a,metric in (("hidden",h,"rms"),("logits",z,"rms"),("p",p,"tv"),
                              ("p_T2",softmax(z/2),"tv"),("p_T4",softmax(z/4),"tv")):
            def measure(k,l):return edit_delta(a[idx(l)]-a[idx(k)],metric).tolist()
            layer[name]={base:measure(base,end) for base,end in (("00","01"),("10","11"),("P0","P1"),("Q0","Q1"))}
        hold=None
        if meta["split"]=="hold":
            uid=meta["uid"]; fn2=fcs/f"{uid}.npz"
            assert hashlib.sha256(fn2.read_bytes()).hexdigest()==seal["forecast_hashes"][uid]
            with np.load(fn2) as pred:
                mae=np.abs(pred["phi"]-resp["11"]).mean(axis=2)
                tv=np.abs(pred["p"]-p[idx("11")]).sum(-1).reshape(3,-1).mean(1)/2
            truth=[["1K","1V","11"].index(s) for s in key[uid]]
            hold=dict(phi_mae=mae.tolist(),probability_tv=tv.tolist(),actual=truth,classifications=seal["labels"][uid])
        rows.append(dict(meta=meta,phi=raw,summary={k:v.tolist() for k,v in main_stats.items()},layers=layer,
                         # background × round × (content RMS, route RMS, sum RMS, cosine, attention TV, max reconstruction error)
                         decomp=decomp.tolist(),diversity=diversity.tolist(),
                         matched_block_zone=np.average(matches[:,3:],axis=0,weights=matches[:,2]).tolist(),hold=hold))
    put=lambda p,v:p.write_text(json.dumps(v,indent=2,allow_nan=False))
    put(HERE/"interventions.json",rows)
    summary={}
    for split in ("all","dev","hold"):
        rs=[r for r in rows if split=="all" or r["meta"]["split"]==split]
        summary[split]=dict(n=len(rs),means={k:np.mean([r["summary"][k] for r in rs],axis=0).tolist() for k in rs[0]["summary"]},
             layers={k:{b:np.mean([r["layers"][k][b] for r in rs],axis=0).tolist() for b in rs[0]["layers"][k]} for k in rs[0]["layers"]},
             decomp=np.mean([r["decomp"] for r in rs],axis=0).tolist(),diversity=np.mean([r["diversity"] for r in rs],axis=0).tolist(),
             matched_zone=np.mean([r["matched_block_zone"] for r in rs],axis=0).tolist())
    held=[r["hold"] for r in rows if r["hold"]]
    pred=np.array([v["classifications"] for v in held]);gold=np.array([v["actual"] for v in held])
    summary["predictions"]=dict(phi_mae=np.mean([h["phi_mae"] for h in held],axis=0).tolist(),
        probability_tv=np.mean([h["probability_tv"] for h in held],axis=0).tolist(),
        correct_per_class=[[int(((pred[:,:,c]==gold)&(gold==k)).sum()) for k in range(3)] for c in range(3)],
        by_seed={})
    for seed in sorted({r["meta"]["seed"] for r in rows if r["hold"]}):
        vals=[r["hold"] for r in rows if r["meta"]["seed"]==seed]
        summary["predictions"]["by_seed"][seed]=np.mean([v["phi_mae"] for v in vals],axis=0).tolist()
    put(HERE/"summary.json",summary)


if __name__=="__main__":
    main()
