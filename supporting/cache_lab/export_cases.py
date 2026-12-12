"""Export the shared evaluation prefixes and a per-seed fingerprint of training data."""
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np
from cases import eval_groups, training
from run import SEEDS, STEPS, BATCH


def main():
    dest=Path('results'); dest.mkdir(exist_ok=True)
    counts={}; ids=set()
    with gzip.open(dest/'eval_prefixes.jsonl.gz','wt',compresslevel=6) as out:
        for n,x,_,meta in eval_groups():
            if meta[0][6:8]!=('new','neutral'):
                continue
            for inp,row in zip(x,meta):
                cid,split,d,m,similar,phase,_,_,_,old,new,foil=row
                assert cid not in ids; ids.add(cid)
                keys=(8*inp[:n,0]+inp[:n,1]).tolist(); vals=inp[:n,2].tolist(); target=int(inp[-1,0]*8+inp[-1,1]); pos=[i for i,k in enumerate(keys) if k==target]
                assert [vals[i] for i in pos]==[old,new] and n-pos[-1]==d and pos[-1]%4==phase
                assert len(set(keys))==m and len({old,new,foil})==3
                near={k for k in keys if k!=target and k//8==target//8}; assert len(near)==similar
                r=dict(case_id=cid,split=split,d=d,M=m,similar=similar,phase=phase,target_key=target,old=old,new=new,foil=foil,event_keys=keys,event_values=vals)
                out.write(json.dumps(r,separators=(',',':'))+'\n'); counts[split]=counts.get(split,0)+1
    data_signature={}
    for seed in SEEDS:
        rng=np.random.default_rng(seed+11500); h=hashlib.sha256()
        for _ in range(STEPS):
            for arr in training(rng,BATCH): h.update(arr.astype('<i8').tobytes())
        data_signature[seed]=h.hexdigest()
    (dest/'data_manifest.json').write_text(json.dumps({'seeds':SEEDS,'eval_prefix_counts':counts,'sha256_training_i64le_inputs_then_labels':data_signature,'training_examples_per_seed':STEPS*BATCH},indent=2))

if __name__=='__main__': main()
