"""Decompose observed native polarity log loss into in-cell shuffle and event pairing."""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"evaluation"))
from score import histories, weights


def summarize(draws):
    return dict(value=draws[0].tolist(),ci95=np.quantile(draws[1:],[.025,.975],axis=0).tolist())


def compute(rows,w):
    ordered = [rows[k] for k in sorted(rows)]
    odds = np.array([r["high_logodds"] for r in ordered]).reshape(128,8,3)
    label = (np.array([r["beta"] for r in ordered]).reshape(128,8,3)>.5).astype(float)
    assert np.all(label.mean(1)==.5)
    actual = np.logaddexp(0, (1-2*label)*odds).mean(1)
    null = (.5*np.logaddexp(0,-odds)+.5*np.logaddexp(0,odds)).mean(1)
    pairing = ((label-.5)*odds).mean(1)
    assert np.allclose(null-actual,pairing,atol=1e-12)
    # Correct ranking by case, evaluated only against opposite labels of the same property.
    pos_neg=(label[:,:,None,:]==1)&(label[:,None,:,:]==0)
    delta=odds[:,:,None,:]-odds[:,None,:,:]
    auc=(((delta>0)+.5*(delta==0))*pos_neg).sum((1,2))/16
    def project(arr):
        return np.einsum("ng,gk->nk",w,np.column_stack((arr,arr.mean(1))),optimize=False)
    return {k:project(x) for k,x in dict(actual=actual,shuffled=null,pairing=pairing,within_auc=auc).items()}


def main():
    w=weights()
    cells={k:compute(v,w) for k,v in histories().items()}
    measures={"/".join(str(x) for x in k):{m:summarize(y) for m,y in v.items()} for k,v in cells.items()}
    contrasts={}
    for s in ("pre","mixed"):
        for t in (0,64):
            for a,b in (("C","B"),("C","A"),("C","E"),("E","A"),("D_raw","D_base"),("D_raw","D_shuffle")):
                u,v=cells[s,a,t],cells[s,b,t]
                gain=v["actual"]-u["actual"]
                reduction=v["shuffled"]-u["shuffled"]
                pair=u["pairing"]-v["pairing"]
                assert np.max(abs(gain-reduction-pair))<1e-12
                contrasts[f"{s}/{a}-{b}/{t}"]={k:summarize(x) for k,x in dict(total_gain=gain,
                    shuffled_loss_reduction=reduction,paired_alignment_gain=pair,within_auc_gain=u["within_auc"]-v["within_auc"]).items()}
    out=dict(columns=["partner","energy","class","mean"],metrics=measures,contrasts=contrasts,
             ci="Paired crossed bootstrap over 8 initialization centers and 16 episodes, 2400 resamples, descriptive 95% intervals.")
    (HERE/"pairing.json").write_text(json.dumps(out,indent=2,allow_nan=False))
    for k,v in contrasts.items():
        if k.endswith("/64") and ("C-B" in k or "C-A" in k or "D_raw-D_base" in k):
            print(k,{m:round(y["value"][-1],4) for m,y in v.items()})


if __name__=="__main__":
    main()
