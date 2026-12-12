"""Summarize pre-specified exposure and recency predictions, counting clusters by seed."""
import json
from pathlib import Path


def main():
    root=Path(__file__).resolve().parent
    records=[json.loads(p.read_text()) for p in sorted((root/'endpoints').glob('*.json'))]
    assert len(records)==24
    groups={}
    for r in records:
        assert r['comparisons']==24 and len(r['probes'])==8
        assert sorted(r['dose'])==[0,0,8,8,32,32,96,96]
        for dom in r['probes']:
            assert len(dom['top20_ids'])==len(dom['top20_p'])==8
            assert all(len(x)==20 for x in dom['top20_ids'])
        groups.setdefault((r['timing'],r['lr']),[]).append(r)
    summary=[]
    for (timing,lr),rs in sorted(groups.items()):
        order=[v['ordered'] for v in rs]; exact=[v['exact'] for v in rs]
        times=[v['within_dose_timing'] for v in rs]
        summary.append(dict(scheduling=timing,lr=lr,seeds=len(rs),domain_hits=sum(exact),
                            domain_n=48,strict_pair_order_hits=sum(order),pair_n=144,
                            order_ambiguous=sum(v['ambiguous'] for v in rs),
                            early_late_correct=sum(x==1 for vals in times for x in vals),early_late_n=18,
                            early_late_abstain=sum(x==0 for vals in times for x in vals),
                            exact_per_seed=exact,ordered_per_seed=order))
    (root/'summary.json').write_text(json.dumps(summary,indent=2))


if __name__=='__main__':main()
