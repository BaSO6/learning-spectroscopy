from core import *
def main():
    stored=ROOT/'banks/prior_keys.json'
    blocked={tuple(x) for x in load(stored)} if stored.exists() else set()
    src=ROOT.parent/'teacher_only'
    for p in [src/'huawei'/f'{s}.json' for s in ['far','near','dev']]+[src/'calibration/huawei/far.json']:
        if p.exists():blocked.update(tuple(encode(q)) for q in load(p))
    output=ROOT/'banks';output.mkdir(exist_ok=True)
    for name,seed,n in [('match',127101,192),('dev',127211,256),('test',127307,320)]:
        rows=[]
        for q in make(seed,4*n,'far'):
            k=tuple(encode(q))
            if k not in blocked:rows.append(q);blocked.add(k)
            if len(rows)==n:break
        assert len(rows)==n;write(output/(name+'.json'),rows)
    seen=set()
    for name,seed in [('dev',127241),('test',127327)]:np.save(output/(name+'.npy'),prompt_bank(np.random.default_rng(seed),192,seen))
if __name__=='__main__':main()
