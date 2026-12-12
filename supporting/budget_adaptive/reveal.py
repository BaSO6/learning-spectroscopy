"""Score one sealed query policy using the historical sealed geometries."""
import hashlib
import json
from pathlib import Path

here=Path(__file__).resolve().parent
pred_file=here/'sealed_predictions.json'
assert hashlib.sha256(pred_file.read_bytes()).hexdigest()==(here/'predictions.sha256').read_text().strip()
rows=json.loads(pred_file.read_text())
truth={r['endpoint']:r for r in json.loads((here.parent/'position_confirmation/sealed_manifest.json').read_text())['truth']}
out={}
for c in ('greedy','top5'):
    tally=dict(exact=0,regular_accepted_wrong=0,regular_abstain=0,regular_tied_includes_truth=0,
               wrong_open=0,open_abstain=0)
    detailed=[]
    for r in rows:
        spec=truth[r['endpoint']]
        obs=r['results'][c]
        regular=spec['mode'] in ('mean','gated','selected')
        expected=[spec['spans'][0],spec['window'],spec['phase']] if regular else None
        if regular:
            if not obs['accept']:
                key='regular_abstain'
            elif [expected]==obs['winning']:
                key='exact'
            elif expected in obs['winning']:
                key='regular_tied_includes_truth'
            else:
                key='regular_accepted_wrong'
        else:
            key='wrong_open' if obs['accept'] else 'open_abstain'
        tally[key]+=1
        detailed.append(dict(id=r['endpoint'],mode=spec['mode'],true=expected,decision=key,
                             selected_d=obs['selected_d'],held=obs['test_r2'],winning=obs['winning'],
                             paired_cost=r['cost']['combined_unique']))
    out[c]=dict(tally=tally,rows=detailed)
out['cost']=dict(union_over_all_endpoints=sum(r['cost']['combined_unique'] for r in rows),
                 min_union=min(r['cost']['combined_unique'] for r in rows),
                 max_union=max(r['cost']['combined_unique'] for r in rows),
                 calls_per_channel_per_endpoint=1548,per_endpoint_limit=1980)
(here/'results.json').write_text(json.dumps(out,indent=2))
for c in ('greedy','top5'):
    print(c,out[c]['tally'])
    for r in out[c]['rows']:
        print(r['id'],r['true'],r['decision'],r['winning'][:2],len(r['winning']),round(r['held'][0],2))
print(out['cost'])
