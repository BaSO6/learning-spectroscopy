"""Select with development gradients and native pre-RL syntax, then write immutable test design."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
d=Path(__file__).resolve().parent
pr=d/'frozen.json'
if pr.exists(): raise SystemExit("Already frozen")
rec=json.loads((d/'dev.json').read_text())
def mean(k,key):
    return float(np.mean([g[key] for g in rec[k]['geometry']]))
eligible=[k for k in rec if min(g['native'] for g in rec[k]['geometry'])>=.9375 and mean(k,'gap')>=.15]
assert eligible
arms={'A':'A_task','B':'B_balanced'}
for key in 'CDE':
    arms[key]=max(eligible,key=lambda candidate:mean(candidate,key))
spec=dict(arms=arms,eligible=eligible,seed_selection="Shared candidate pool C/D/E; both development init native vocabulary grammatical high/low fraction >=0.9375, average fifth percentile min(high,low)-best_other>=0.15. C maximizes mean diagonal audit/policy cosine, D maximizes minimum write singular value, E minimizes relabel-safe cross-question mean-square target kernel (c=2).",eta=.16,steps=160,retention_steps=[0,64],seeds=[263,269,277,281,283,293],mixes=4,baseline_sft=80,held_task_pids=[84,85],held_audit_pids=[86,87],test="7 high/low Walsh axes, yz−xyz, four seeded random three-term mixtures, each with reversed sign. Full vocabulary greedy high/low. Retention 64 ordinary steps on a different nonconstant modular-arithmetic rule, LR .035. Strict success = E beats every comparator on all 3 orders + mixtures after continuation; descriptive & per-seed contrasts.",run_sha=hashlib.sha256((d/'run.py').read_bytes()).hexdigest(),dev_sha=hashlib.sha256((d/'dev.json').read_bytes()).hexdigest())
pr.write_text(json.dumps(spec,indent=2))
print(json.dumps(spec,indent=2))
