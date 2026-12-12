"""Reconstruct the literal input-query ledger from sealed policy decisions, without reading model outputs."""
import gzip
import json
from pathlib import Path

here=Path(__file__).resolve().parent
rows=json.loads((here/'sealed_predictions.json').read_text())

def calls(ns,ds,trials):
    return {(n,d,t,q,edit) for n in ns for d in ds for t in trials for q in range(2) for edit in range(3)}

base=calls(range(38,46),(3,7,11,19),range(3))
confirm=calls(range(47,52),(2,4,8,10,17,25),(29,30,31))
assert len(base)==576 and len(confirm)==540
with gzip.open(here/'query_ledger.jsonl.gz','wt') as f:
    for row in rows:
        streams={}
        for c in ('greedy','top5'):
            extra=calls(range(38,46),row['results'][c]['selected_d'],(9,10,11))
            assert len(extra)==432 and not base&extra and not confirm&extra
            streams[c]=base|confirm|extra
        union=streams['top5']|streams['greedy']
        assert len(union)==row['cost']['combined_unique']<=1980
        for key in sorted(union):
            f.write(json.dumps([row['endpoint'],*key,int(key in streams['greedy']),int(key in streams['top5'])],
                               separators=(',',':'))+'\n')
