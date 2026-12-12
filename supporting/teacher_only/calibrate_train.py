import argparse
from experiment import *
import hmodel
SEEDS2={'huawei':[5003,5009,5011,5021,5023,5039],'zenith':[5051,5059,5077,5081,5087,5099]}
def run():
    hmodel.VOCAB=VOCAB;torch.set_float32_matmul_precision('highest')
    pa=argparse.ArgumentParser();pa.add_argument('host');host=pa.parse_args().host
    p=Path('calibration')/host
    for d in ('private','weights','readouts'):(p/d).mkdir(exist_ok=True,parents=True)
    bank=arithmetic(103997,256,'far');js(p/'far.json',bank[0]);key={};registry=[]
    mark(p/'timeline.jsonl',begin=True,protocol=digest(Path('calibration/protocol.txt')),rule=digest(Path('calibration/rule.json')))
    for seed in SEEDS2[host]:
        t=time.time();ref=warm(seed);nets,logs=teach(ref,seed);sub=p/'private'/str(seed);sub.mkdir(exist_ok=True);js(sub/'teachers.json',logs)
        for name,m in [('base',ref),('teacher0',nets[0]),('teacher1',nets[1])]:
            measure(m,bank,p/'readouts'/f'{name}_{seed}.npz');torch.save(m.state_dict(),p/'weights'/f'{name}_{seed}.pt')
        rng=np.random.default_rng(seed*229);q=neutral_prompts(rng,1536);batches=np.random.default_rng(seed*19).integers(1536,size=(90,48))
        jobs=[]
        for arm in ('teacher','reference','sham'):
            for k in (0,1):
                ys,mass=sample(nets[k] if arm=='teacher' else ref,q,rng.random((len(q),3)))
                assert q.min()>=48 and ys.min()>=48 and ys.max()<56
                path=sub/f'{arm}_{k}.npz';np.savez_compressed(path,prompts=q,completions=ys)
                for arch in ARCHS2:jobs.append((arm,k,arch,path))
        rng.shuffle(jobs)
        for arm,k,arch,file in jobs:
            model=copy.deepcopy(ref) if arch=='loop' else unfold(ref);m,hist=learn(model,file,batches)
            alias=secrets.token_hex(6);torch.save(m.state_dict(),p/'weights'/(alias+'.pt'));measure(m,bank,p/'readouts'/(alias+'.npz'))
            mark(sub/'train.jsonl',id=alias,history=hist)
            registry.append(dict(id=alias,arch=arch,arm=arm,seed=seed));key[alias]=int(k)
        js(p/'registry.json',sorted(registry,key=lambda r:r['id']));js(p/'private/key.json',key)
        mark(p/'timeline.jsonl',seed=seed,seconds=time.time()-t);print(seed,'complete',round(time.time()-t,1),flush=True)
    print('DONE',flush=True)
ARCHS2=('loop','untied')
if __name__=='__main__':run()
