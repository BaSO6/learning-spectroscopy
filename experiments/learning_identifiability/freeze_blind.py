"""Run the blind observer locally with JSON on stdin, before downloading the private key or targets."""
import hashlib
import json
from pathlib import Path
import subprocess

base=Path(__file__).resolve().parent
results=base/'results'
files=['p2_commit.json','p2_library.json','p2_support.json']
inputs=[json.loads((results/f).read_text()) for f in files]
if not all(isinstance(x,dict) for x in inputs) or len(inputs[1])!=16 or len(inputs[2])!=32:
    raise ValueError('Incomplete blind interface.')
if any((results/f).exists() for f in ('p2_key.json','p2_future_private.json')):
    raise RuntimeError('Run on a fresh pre-reveal directory.')
program=(base/'p2_blind.py').read_text()
policy='(version 1)(allow default)(deny network*)(deny file-write*)(deny file-read* (subpath "'+str(Path.home())+'"))'
res=subprocess.run(['/usr/bin/sandbox-exec','-p',policy,'/usr/bin/python3','-I','-S','-B','-c',program],
                   input=json.dumps(inputs[1:]),capture_output=True,text=True,cwd='/private/tmp',check=True)
pred=json.loads(res.stdout)
assert set(pred)==set(inputs[2])
target=results/'p2_frozen.json'
with target.open('x') as f:
    f.write(res.stdout)
manifest={f:hashlib.sha256((results/f).read_bytes()).hexdigest() for f in files+['p2_frozen.json']}
manifest['observer_sha256']=hashlib.sha256(program.encode()).hexdigest()
(results/'p2_freeze_receipt.json').write_text(json.dumps(manifest,indent=2))
