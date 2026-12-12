"""Recreate the counted inputs and score the saved Top-5 view without model inference."""
import gzip
import hashlib
import json
from pathlib import Path
import tempfile
import numpy as np

from common import HERE, OLD, ENDPOINT, NEW_SEED, LENGTHS, trials
import fixture
import estimate

def leaves(data):
    if isinstance(data, dict):
        return (item for key in sorted(data) for item in leaves(data[key]))
    if isinstance(data, list):
        return (item for value in data for item in leaves(value))
    return [data]

def main():
    fixture.SEED=NEW_SEED
    ledger=json.loads((HERE/"ledger.json").read_text())
    ix=0
    for n in LENGTHS:
        data,_=fixture.fixture(n,5)
        for t in trials(n):
            for q in range(2):
                for e in range(3):
                    record=data.reshape(2,3,48,n+2,4)[q,e,t]
                    sha=hashlib.sha256(record.astype("<i8").tobytes()).hexdigest()
                    assert ledger[ix]==dict(n=n,d=5,trial=t,key=q,edit=e,sha256=sha)
                    ix+=1
    with gzip.open(OLD/"input_ledger.jsonl.gz","rt") as f:
        old_hash={json.loads(line)[-1] for line in f}
    assert ix==78 and len(old_hash | {x["sha256"] for x in ledger})==1998
    receipt=json.loads((HERE/"receipt.json").read_text())
    assert receipt["checkpoint_sha256"]==hashlib.sha256((OLD/"checkpoints"/(ENDPOINT+".pt")).read_bytes()).hexdigest()
    obs=HERE/"top5.npz"
    with np.load(obs) as raw:
        ids,vals=raw["ids"], raw["probability"]
        assert ids.shape==vals.shape==(13,2,3,5)
        assert np.all(np.diff(np.sort(ids,axis=-1),axis=-1)>0)
        assert np.all(np.diff(vals,axis=-1)<=0) and np.all(vals.sum(axis=-1)<=1.00001)
    expected=json.loads((HERE/"results.json").read_text())
    with tempfile.TemporaryDirectory() as tmp:
        estimate.HERE=Path(tmp)
        (estimate.HERE/"top5.npz").symlink_to(obs)
        estimate.main()
        measured=json.loads((estimate.HERE/"results.json").read_text())
    assert expected.keys()==measured.keys()
    assert np.allclose(list(leaves(expected)),list(leaves(measured)),rtol=1e-10,atol=1e-11)
    print("All 78 input hashes, total 1,998, Top-5 interface, checkpoint and fitted results verified.")
if __name__=="__main__":
    main()
