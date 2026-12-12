"""Verify transferred FP32 displacements before packaging the nine evaluable endpoints."""
import hashlib
import sys
import tarfile
from pathlib import Path
import numpy as np
from protocol import DATA,ARMS,ROOT,load,save
def archive(incoming):
    path=ROOT/'full_parameter_endpoints.tar'
    temp=path.with_suffix('.part')
    merged=[]
    with tarfile.open(temp,'w') as tar:
        for a in ARMS:
            for ep in range(3):
                pair=incoming/f'{a}_{ep}.npz'
                score=load(DATA/'scores'/a/f'{ep}.json')
                pred=load(DATA/'predictions'/a/f'{ep}_recovered.json')
                with np.load(pair) as z:
                    assert set(z.files)=={'truth','recovered'}
                    y=z['truth'];yh=z['recovered']
                for arr,rec in ((y,score['true_trace']),(yh,pred)):
                    assert arr.dtype==np.float32 and arr.size==score['active']
                    assert hashlib.sha256(memoryview(arr).cast('B')).hexdigest()==rec['steps'][-1]['state_sha']
                sums=np.zeros(3)
                block=np.asarray(score['blocks'][-1]['recovered']['displacement'])
                start=0
                for j,n in enumerate(score['sizes']):
                    b=np.zeros(3)
                    for k in range(start,start+n,524288):
                        right=min(k+524288,start+n)
                        xx=y[k:right].astype('float64')
                        yy=yh[k:right].astype('float64')
                        b += [xx@xx,yy@yy,(xx-yy)@(xx-yy)]
                    assert np.allclose(b,block[j],rtol=1e-9,atol=1e-23)
                    sums+=b
                    start+=n
                merged.append(dict(arm=a,episode=ep+1,relative_l2=float(np.sqrt(sums[2]/sums[0]))))
                tar.add(pair,arcname=pair.name,recursive=False)
    temp.replace(path)
    save(DATA/'checks'/'local_full_arrays.json',merged)
    print(path,path.stat().st_size)
if __name__=='__main__':archive(Path(sys.argv[1]))
