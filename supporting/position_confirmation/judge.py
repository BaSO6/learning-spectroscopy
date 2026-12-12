"""Join frozen anonymous estimates to the sealed key only after inference finishes."""
import json
from pathlib import Path
from statistics import mean

base=Path(__file__).parent


def main():
    spec=json.loads((base/'sealed_manifest.json').read_text())['truth']
    guessed={v['run']:v for v in json.loads((base/'inference.json').read_text())}
    assert len(spec)==len(guessed)==10
    rows=[]
    for s in spec:
        r=guessed[s['endpoint']]
        sets=r['configs']
        accept=r['heldout_r2'][0]>=.10
        uniform=s['mode'] in ('mean','gated','selected')
        actual=[s['spans'][0],s['window'],s['phase']] if uniform else None
        rows.append(dict(endpoint=s['endpoint'],seed=s['seed'],mode=s['mode'],
                         physical_widths=s['spans'],physical_window=s['window'],physical_phase=s['phase'],
                         accepted=accept,top_configs=sets,fit_r2=r['fit_r2'],held_r2=r['heldout_r2'],
                         mean_pcorrect=r['avg_pcorrect_test'],
                         hit_set=bool(uniform and accept and actual in sets),
                         exact_unique=bool(uniform and accept and sets==[actual]),
                         width_phase_unique=bool(uniform and accept and all(
                             x[0]==actual[0] and x[2]==actual[2] for x in sets)),
                         window_unique=bool(uniform and accept and all(x[1]==actual[1] for x in sets))))
    periodic=[r for r in rows if r['mode'] in ('mean','gated','selected')]
    controls=[r for r in rows if r['mode'] in ('full','irregular')]
    summary=dict(periodic_runs=len(periodic),periodic_accepted=sum(r['accepted'] for r in periodic),
                 all_parameters_unique=sum(r['exact_unique'] for r in periodic),
                 true_in_estimate_set=sum(r['hit_set'] for r in periodic),
                 width_and_phase_unique=sum(r['width_phase_unique'] for r in periodic),
                 window_unique=sum(r['window_unique'] for r in periodic),
                 control_runs=len(controls),control_false_positive=sum(r['accepted'] for r in controls))
    out=dict(summary=summary,rows=rows)
    (base/'summary.json').write_text(json.dumps(out,indent=2))
    print(summary)
    for r in rows:
        cfg=r['top_configs']
        print(r['mode'],r['seed'],r['physical_widths'],r['physical_window'],r['physical_phase'],
              r['accepted'],cfg[:12],len(cfg),[round(v,3) for v in r['held_r2']],round(r['mean_pcorrect'],3))


if __name__=='__main__':
    main()
