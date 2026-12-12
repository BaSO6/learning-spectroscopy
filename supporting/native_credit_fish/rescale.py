"""Development-only rescaling; remain fixed across all arms and held-out models."""
from pilot import *
source=HERE/'frozen.json'
p=json.loads(source.read_text())
p['previous_sha256']=hashlib.sha256(source.read_bytes()).hexdigest()
p['selection_scale']=3
for n in p['metrics']:
    p['metrics'][n]['objective_at_scale3']=float(np.mean([((np.asarray(d[n]['raw'])/3-H.numpy())**2).mean() for d in p['dev'].values()]))
p['which']['E']=min(p['metrics'],key=lambda n:p['metrics'][n]['objective_at_scale3'])
out=HERE/'scale3.json'
assert not out.exists()
out.write_text(json.dumps(p))
print(p['which'])
