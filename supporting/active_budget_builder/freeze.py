"""One-shot deterministic ground-truth manifest. The estimator reads only anonymous CSVs."""
import hashlib
import json
import random
from pathlib import Path

def main():
    rng=random.Random(6927413)
    out=Path(__file__).parent
    rows=[]
    for seed in (29611,31847,37409):
        for mode in ('mean','gated','selected','full','irregular'):
            spans=None
            w=None
            phase=None
            if mode!='full':
                w=rng.randint(4,14)
                spans=[rng.randint(3,7)] if mode!='irregular' else rng.sample(range(3,8),3)
                phase=rng.randrange(spans[0])
            rows.append(dict(seed=seed,mode=mode,spans=spans,window=w,phase=phase,
                             selector_topk=2 if mode=='selected' else None,
                             endpoint=hashlib.sha256(f'pc-{rng.random()}'.encode()).hexdigest()[:12]))
    public = sorted(r["endpoint"] for r in rows)
    assert len(set(public)) == 15
    (out / "anonymous" / "endpoint_ids.json").write_text(json.dumps(public, indent=2))
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (out/'source'/'reference').glob('*.py')}
    (out/'sealed_manifest.json').write_text(json.dumps(dict(truth=rows,frozen_source_hashes=hashes),indent=2))
if __name__=='__main__':
    main()
