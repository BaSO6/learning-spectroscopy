"""Interpret frozen rank queries within every compatible history at the shared observation."""
from collections import defaultdict
from pathlib import Path
import json
import numpy as np
from score import read_rows

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent


def basic(rows):
    share=np.asarray([r['true_gap'] for r in rows])
    take=np.asarray([not r['abstain'] for r in rows])
    return {'n':len(rows),'coverage':float(take.mean()),'wins':int((share>1e-6).sum()),
            'losses':int((share< -1e-6).sum()),'ties':int((abs(share)<=1e-6).sum()),
            'mean_signed_gap':float(share.mean()),'accepted_n':int(take.sum()),
            'accepted_win_rate':float((share[take]>1e-6).mean()) if take.any() else None}


def rank_audit():
    refs=json.loads((HERE/'prediction-seals.json').read_text())
    truth=read_rows(HERE/'truth.jsonl')
    by_id={r['id']:r for r in truth}
    support=defaultdict(dict)
    for r in truth:
        support[r['arm'],r['theta_sha256'],r['query']][r['law']]=r
    claims=json.loads((ROOT/refs['signature_claims']).read_text())
    expanded=[]
    universal=defaultdict(list)
    for c in claims:
        hi,lo=by_id[c['larger_id']],by_id[c['smaller_id']]
        assert hi['theta_sha256']==lo['theta_sha256']==c['theta_sha256'] and hi['arm']==lo['arm']==c['arm']
        rows1=support[c['arm'],c['theta_sha256'],hi['query']]
        rows0=support[c['arm'],c['theta_sha256'],lo['query']]
        assert rows1.keys()==rows0.keys()
        gaps=[]
        for law in rows1:
            a,b=rows1[law],rows0[law]
            assert a['episode']==b['episode'] and a['init']==b['init']
            gap=a['rho']-b['rho']
            gaps.append(gap)
            expanded.append(dict(arm=c['arm'],reader=c['reader'],init=a['init'],episode=a['episode'],
                                 law=law,larger=hi['query'],smaller=lo['query'],true_gap=gap,abstain=c['abstain']))
        universal[c['arm']+'|'+c['reader']].append((min(gaps),max(gaps),c['abstain']))
    by=defaultdict(list)
    for r in expanded:
        for suf in ['', '|'+r['law']]:
            by[r['arm']+'|'+r['reader']+suf].append(r)
    out={'note':'Every claim is recomputed under each compatible true law. Threshold for a truth tie is 1e-6.',
         'expanded':{k:basic(v) for k,v in by.items()},'per_endpoint':{}}
    for k,v in universal.items():
        lo,hi,abst=map(np.array,zip(*v))
        out['per_endpoint'][k]={'endpoints':len(v),'n_pass_for_all_laws':int((lo>1e-6).sum()),
           'n_loss_for_all_laws':int((hi< -1e-6).sum()),'n_conflicting_law_signs':int(((lo< -1e-6)&(hi>1e-6)).sum()),
           'accepted':int((~abst).sum()),'accepted_universal_win_rate':float((lo[~abst]>1e-6).mean()) if (~abst).any() else None}
    with (HERE/'rank-audit.json').open('x') as f:
        json.dump(out,f,indent=2,allow_nan=False)
        f.write('\n')
    with (HERE/'rank-matched-truth.jsonl').open('x') as f:
        for r in expanded:
            f.write(json.dumps(r)+'\n')


if __name__=='__main__':
    rank_audit()
