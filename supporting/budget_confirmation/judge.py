"""Join secret geometry only after predictions have been written and checksummed."""
import csv
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path

HERE=Path(__file__).resolve().parent


def main():
    predicted=HERE/'anonymous_estimates.json'
    sealed=(HERE/'predictions.sha256').read_text().split()[0]
    assert hashlib.sha256(predicted.read_bytes()).hexdigest()==sealed
    data=json.loads(predicted.read_text())
    truth={r['endpoint']:r for r in json.loads((HERE/'sealed_manifest.json').read_text())['truth']}
    assert len(data)==20 and len(truth)==10
    limits={r['endpoint']:r for r in json.loads((HERE/'run_metadata.json').read_text())['runs']}
    with gzip.open(HERE/'input_ledger.jsonl.gz','rt') as f:
        ledger=[json.loads(line) for line in f]
    assert len(ledger)==len(set(r[-1] for r in ledger))==1920
    assert Counter(r[0] for r in ledger)=={'fit':1200,'test':720}
    summary={}
    rows=[]
    for channel in ('greedy','top5'):
        counts=Counter()
        for r in [v for v in data if v['channel']==channel]:
            t=truth[r['run']]
            assert (limits[r['run']]['shared_calls'],r['queries'])==(1920,1920)
            pos=t['mode'] in ('mean','selected','gated')
            gold=[t['spans'][0],t['window'],t['phase']] if pos else None
            if not pos:
                decision='open_false_accept' if r['accepted'] else 'open_reject'
            elif not r['accepted']:
                decision='regular_reject'
            elif r['configs']==[gold]:
                decision='regular_exact'
            elif gold in r['configs']:
                decision='regular_tied_contains_truth'
            else:
                decision='regular_wrong'
            counts[decision]+=1
            rows.append(dict(endpoint=r['run'],seed=t['seed'],mode=t['mode'],channel=channel,
                             actual=gold,decision=decision,fit_r2=r['fit_r2'],held_r2=r['heldout_r2'],
                             estimate=r['configs'],reject_reason=r['reason']))
        summary[channel]=counts
    (HERE/'summary.json').write_text(json.dumps(dict(summary=summary,per_endpoint=rows,
                       fit_calls_per_endpoint=1200,held_calls_per_endpoint=720,
                       shared_calls_over_all=19200),indent=2))
    print(summary)
    for r in rows:
        print(r['channel'],r['mode'],r['seed'],r['actual'],r['decision'],r['held_r2'],r['estimate'][:2])


if __name__=='__main__':
    main()
