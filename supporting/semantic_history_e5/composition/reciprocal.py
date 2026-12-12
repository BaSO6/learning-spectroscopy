"""Materialize an independent frozen run from the measured source; retain a small, auditable source diff."""
import difflib
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'reciprocal'
OUT.mkdir(exist_ok=True)
original=json.loads((ROOT/'manifest.json').read_text())['files']
for name,h in original.items():
    assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==h,name

updates={
 'model.py':[
    ('str(ROOT.parents[1])','str(ROOT.parents[2])'),
    ('DEV_MASK = (0,3,5,6)','DEV_MASK = (1,2,4,7)'),
    ('TEST_MASK = (1,2,4,7)','TEST_MASK = (0,3,5,6)'),
    ('63001+103*i','155011+101*i'),('90281+113*i','197101+109*i'),
    ('9803101+173*i','9913601+179*i')],
 'experiment.py':[
    ('810000,810192','830000,830192'),('860000,860032','890000,890032'),
    ('../../semantic_history_e1/core.py','../../../semantic_history_e1/core.py')]
}
patch=[]
for name,replacements in updates.items():
    text=(ROOT/name).read_text()
    revised=text
    for a,b in replacements:
        if a not in revised: raise ValueError(a)
        revised=revised.replace(a,b)
    with (OUT/name).open('x') as f:
        f.write(revised)
    patch.extend(difflib.unified_diff(text.splitlines(keepends=True),revised.splitlines(keepends=True),
                         fromfile='../'+name,tofile=name))
(OUT/'changes.diff').write_text(''.join(patch))
