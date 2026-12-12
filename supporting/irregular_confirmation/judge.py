import json
from pathlib import Path

def canonical(values):
    return min(tuple(values[i:]+values[:i]) for i in range(len(values)))


def truth(row):
    gaps=row['spans']
    p=sum(gaps)
    start=-row['phase']
    residues=[]
    for width in gaps:
        residues.append(start%p)
        start+=width
    return p, sorted(residues)


def join(spec,raw):
    rows=[]
    for r in spec:
        pred=next(s for s in raw['rows'] if s['endpoint']==r['endpoint'])
        ws=pred['winners']
        adj=min(v['held_adj_r2'] for v in ws)
        gap=min(v['held_gap2_r2'] for v in ws)
        valid=adj>=.1
        numerical=r['mode']=='irregular'
        period,offsets=truth(r) if numerical else (None,None)
        per=valid and numerical and all(v['period']==period for v in ws)
        widths=valid and numerical and all(canonical(v['ordered_widths'])==canonical(r['spans']) for v in ws)
        origin=bool(per and all(v['boundaries']==offsets for v in ws))
        wind=valid and numerical and all(v['window']==r['window'] for v in ws)
        rows.append(dict(endpoint=r['endpoint'],seed=r['seed'],mode=r['mode'],
                         physical_widths=r['spans'],physical_w=r['window'],physical_phi=r['phase'],
                         physical_period=period,physical_residues=offsets,fit_r2=pred['fit_r2'],
                         predictions=ws,adjacent_accept=valid,gap2_accept=gap>=.1,
                         worst_adj_r2=adj,worst_gap2_r2=gap,period_correct=per,
                         cyclic_widths_correct=widths,phase_correct=origin,window_correct=wind,
                         exact=bool(widths and origin and wind and len(ws)==1)))
    return rows


def main():
    root=Path(__file__).parent
    m=json.loads((root/'sealed_manifest.json').read_text())
    out={}
    for stage,path in [('dev','dev_inference.json'),('held','inference.json')]:
        out[stage]=join(m[stage],json.loads((root/path).read_text()))
    (root/'summary.json').write_text(json.dumps(out,indent=2))
    for k,g in out.items():
        for r in g:
            print(k,r['mode'],r['seed'],r['physical_widths'],r['physical_period'],r['physical_residues'],
                  r['physical_w'],r['predictions'][0],r['exact'])


if __name__=='__main__':
    main()
