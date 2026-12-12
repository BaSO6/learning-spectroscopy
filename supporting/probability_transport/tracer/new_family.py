"""Extrapolate the frozen rule to independent modular-addition problems with unseen operands."""
import argparse,hashlib,json,os
from pathlib import Path
import numpy as np
from design import HERE,make,answer,form,verify
import experiment as e
OUT=HERE/'modular'
def cases():
    rng=np.random.default_rng(5590071); rows=make(4495921,256,1200000,True)
    for q in rows:
        i,j=rng.integers(2,10,size=2);q['inc_x']=int(i);q['inc_y']=int(j);q['op']=int(i%2+2*(j%2))
        assert answer(q)==2*((q['x']+i)%2)+(q['y']+j)%2
    return rows
def text(q,swap):
    from design import COLORS,STATIONS
    menu='B or A; Y X or X Y' if swap else 'A or B; X Y or Y X'
    return (f"Card {(q['serial']*589021+59871)%2000003:07d} {COLORS[q['color']]} {STATIONS[q['station']]}. "
            f"Start ({q['x']},{q['y']}). X: add {q['inc_x']} to x modulo 2. Y: add {q['inc_y']} to y modulo 2. "
            f"Format: {menu}; final digit 2*x+y. Record:")
def run(arm):
    e.verify_seal(); rows=cases()
    cfg=json.loads((OUT/'cases.json').read_text());assert cfg==rows
    assert hashlib.sha256((OUT/'cases.json').read_bytes()).hexdigest()==(OUT/'cases.sha256').read_text()
    orig=e.init_data
    def newdata():
        _,t=orig(); return {'held':rows},t
    # Same evaluator and original frozen adapters. Its seal checker must still refer to original assets.
    seal=e.verify_seal
    def verify_original():
        save=e.HERE;e.HERE=HERE
        try:seal()
        finally:e.HERE=save
    e.verify_seal=verify_original;e.HERE=OUT;e.prompt=text
    def newdata():
        t=e.AutoTokenizer.from_pretrained(e.BASE,trust_remote_code=True);return {'held':rows},t
    e.init_data=newdata
    e.evaluate(0 if arm=='base' else 619,arm)
if __name__=='__main__':
    import sys
    if sys.argv[1]=='prepare':
        OUT.mkdir(exist_ok=True);rows=cases()
        _,tok=e.init_data()
        for q in rows:
            for s in (0,1):
                prefix=text(q,s);pi=e.enc(tok,prefix)
                for t in (0,1):
                    for v in (0,1):
                        tokens=form(t,v,answer(q));assert verify(q,tokens)[2]
                        assert pi+e.ids_for(tok,tokens)==e.enc(tok,prefix+e.render(tokens))
        (OUT/'cases.json').write_text(json.dumps(rows))
        (OUT/'cases.sha256').write_text(hashlib.sha256((OUT/'cases.json').read_bytes()).hexdigest())
    else:run(sys.argv[1])
