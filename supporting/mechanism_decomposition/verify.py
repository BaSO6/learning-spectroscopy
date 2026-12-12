"""Verify the evidence bundle from recorded logits and sealed predictions without GPU access."""
from pathlib import Path
import hashlib,json
import numpy as np
from prepare import HERE,softmax,features


def check_list(path):
    for row in path.read_text().splitlines():
        checksum,name=row.split(None,1)
        assert hashlib.sha256((HERE/name.strip()).read_bytes()).hexdigest()==checksum


def main():
    check_list(HERE/"before.sha256");check_list(HERE/"before_transfer.sha256")
    check_list(HERE/"before_training.sha256")
    weight_hashes = set()
    def check_weight(path, expected):
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected
        weight_hashes.add(expected)
    preds=json.loads((HERE/"forecasts/sealed.json").read_text())
    assert hashlib.sha256((HERE/"forecasts/sealed.json").read_bytes()).hexdigest()==(HERE/"forecasts/sealed.sha256").read_text()
    rows=json.loads((HERE/"interventions.json").read_text())
    checks=[]
    for row in rows:
        meta=row["meta"];uid=meta["uid"]
        check_weight(HERE.parent/meta["weight_dir"]/"checkpoints"/f"{uid}.pt",meta["weight_sha256"])
        with np.load(HERE/"arrays"/f"{uid}.npz") as f:
            modes=f["models"].tolist(); z=f["logits"].astype(float)
            assert z.shape==(18,18,2,3,16) and np.isfinite(z).all()
            prob=softmax(z);panel=f["panel"]
            for name in ("00","10","01","11"):
                fcalc=features(prob[modes.index(name)],panel)[0]
                assert np.allclose(fcalc,row["phi"][name],rtol=1e-9,atol=1e-12)
            if row["hold"]:
                forecast=HERE/"forecasts"/f"{uid}.npz"
                assert hashlib.sha256(forecast.read_bytes()).hexdigest()==preds["forecast_hashes"][uid]
                with np.load(forecast) as pred:
                    assert np.all(pred["p"]>=-1e-12) and np.allclose(pred["p"].sum(-1),1)
                    actual=prob[modes.index("11")]
                    measured=np.abs(actual-pred["p"]).sum(-1).reshape(3,-1).mean(1)/2
                    assert np.allclose(measured,row["hold"]["probability_tv"],atol=1e-10)
            checks.append(float(f["decomp"][...,-1].max()))
        assert meta["calls"]==1968 and meta["distinct"]==108
    transfer=json.loads((HERE/"transfer.json").read_text())
    for row in transfer:
        check_weight(HERE.parent/"budget_confirmation"/"checkpoints"/f"{row['uid']}.pt",row["frozen_weight_sha256"])
        with np.load(HERE/"transfer_arrays"/f"{row['uid']}.npz") as f:
            p=f["prob"];gold=f["gold"];modes=f["modes"].tolist()
            assert p.size==1080*16 and np.allclose(p.sum(-1),1)
            v=np.take_along_axis(p,np.broadcast_to(gold[None,...,None],p.shape[:-1]+(1,)),-1)
            for key,val in zip(modes,v.mean((1,2,3,4))): assert abs(row["correct"][key]-val)<1e-10
    assert len(rows)==18 and len(transfer)==10 and len(weight_hashes)==28
    training = json.loads((HERE/"training_interaction.json").read_text())
    assert len(training["results"]) == 20 and training["calls_per_weight"] == 48*6*4+6
    for row in training["results"]:
        name = f"{row['seed']}_{row['recipe']}_{row['horizon']}"
        check_weight(HERE.parent/"training_lab"/"runs"/f"{name}.pt",row["weight_hash"])
        with np.load(HERE/"training_arrays"/f"{name}.npz") as f:
            prob = softmax(f["logits"].astype(float))
            assert prob.shape==(4,48,2,3,80)
            grid = np.stack([features(x, f["panel"])[0] for x in prob])
            gamma = (grid[3]-grid[2])-(grid[1]-grid[0])
            assert np.allclose(np.abs(gamma).mean(1),row["gamma_abs"])
    assert len(weight_hashes)==48
    training_calls = len(training["results"])*training["calls_per_weight"]
    summary=dict(phase_1_checkpoints=18,forecast_holdouts=10,independent_repair_transfer=10,
                 phase1_calls=18*1968,transfer_calls=10*1080,training_factorial_checkpoints=20,
                 training_factorial_calls=training_calls,total_new_whitebox_rows=18*1968+10*1080+training_calls,
                 distinct_weights=len(weight_hashes),
                 max_native_logit_error=max(v for r in rows for v in r['meta']['checks'].values()),
                 max_training_factorial_native_error=max(r["native_error"] for r in training["results"]),
                 max_attention_identity_error=max(checks),matches_frozen_hashes=True)
    (HERE/"verification.json").write_text(json.dumps(summary,indent=2))
    print(summary)


if __name__=="__main__":main()
