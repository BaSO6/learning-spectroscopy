from pathlib import Path
import hashlib
import json
import random

def main():
    root=Path(__file__).parent
    rng=random.Random(374911)
    old=json.loads((root.parent/'position_confirmation/sealed_manifest.json').read_text())
    dev=[r for r in old['truth'] if r['mode']=='irregular']
    held=[]
    for seed,mode,count in [(9901,'irregular',3),(10211,'irregular',4),(11839,'irregular',2),
                            (9901,'full',0),(10211,'long',19)]:
        if count:
            if mode=='long':
                widths=rng.choices(range(3,8),k=count)
            else:
                widths=rng.sample(range(3,8),count)
            phi=rng.randrange(widths[0])
            window=rng.randint(4,14)
        else:
            phi=window=widths=None
        held.append(dict(seed=seed,mode=mode,spans=widths,window=window,phase=phi,
                         endpoint=hashlib.sha256(f'irreg_{rng.random()}'.encode()).hexdigest()[:12]))
    (root/'sealed_manifest.json').write_text(json.dumps(dict(dev=dev,held=held),indent=2))
if __name__=='__main__':
    main()
