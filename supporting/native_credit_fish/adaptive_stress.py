"""Independent post-selection new-task stress for per-base corpus selection."""
import time,sys
from stress_cards import *
import stress_cards as sc
CANDS=('ordinary','balanced','one_pattern','unrelated','shared3','shared4','ortho0','ortho1','ortho2','ortho3')
for n in CANDS:
    for tab in cards.fact_tables(n):
        for v in tab:
            t=tuple(v.int().tolist());sc.seen.update((t,tuple(1-i for i in t)))
rng=np.random.default_rng(617181)
while True:
    cl=tuple(rng.permutation([0]*4+[1]*4).tolist())
    if cl not in sc.seen:break
sc.truth=torch.tensor(cl,dtype=torch.bool);sc.seen.update((cl,tuple(1-i for i in cl)))
seeds=(9901,9907,9923,9929,9931,9941)
plan=HERE/'adaptive_stress_protocol.json'
if not plan.exists():
    plan.write_text(json.dumps(dict(seeds=seeds,normal_label=cl,step=64,lr=.015,selection='same checkpoint-specific C/D/E choices already committed, frozen before this entirely separate test',rulebook={s:[(n,b.tolist()) for n,b in sc.protected_judges(s)] for s in seeds},src=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())))
for arg in sys.argv[1:]:
    seed=int(arg);assert seed in seeds
    lock=HERE/f'adaptive_freeze{seed}.json'
    # Running discipline: evaluate only after the selector file is atomically closed.
    while not lock.exists():time.sleep(4)
    data=json.loads(lock.read_text()); results={}
    for n in sorted(set(data['selectors'][a] for a in 'CDE')):
        arr=sc.run(seed,n)
        print('fresh stress',seed,n,[np.mean([r['snapshots'][i]['greedy'] for r in arr]) for i in (0,1)],flush=True)
        results[n]=arr
    dest=HERE/f'adaptstress{seed}.json'
    assert not dest.exists()
    dest.write_text(json.dumps(dict(seed=seed,freeze=hashlib.sha256(lock.read_bytes()).hexdigest(),protocol=hashlib.sha256(plan.read_bytes()).hexdigest(),groups=results)))
