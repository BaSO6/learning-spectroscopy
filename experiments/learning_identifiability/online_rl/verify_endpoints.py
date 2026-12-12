"""Independent CPU verification of all stored full-dimensional final displacements."""
import hashlib
import numpy as np
from protocol import ARMS, DATA, load, save
def main():
    checks=[]
    for arm in ARMS:
        for ep in range(3):
            p=DATA/'endpoints'/arm
            score=load(DATA/'scores'/arm/f'{ep}.json')
            pred=load(DATA/'predictions'/arm/f'{ep}_recovered.json')
            truth=np.load(p/f'{ep}_truth.npy',mmap_mode='r')
            sim=np.load(p/f'{ep}_recovered.npy',mmap_mode='r')
            for arr,expected in [(truth,score['true_trace']['steps'][-1]),(sim,pred['steps'][-1])]:
                assert hashlib.sha256(memoryview(arr).cast('B')).hexdigest()==expected['state_sha']
            obs=[]
            start=0
            for n in score['sizes']:
                sums=np.zeros(3)
                for i in range(start,start+n,1000000):
                    j=min(i+1000000,start+n)
                    a,b=truth[i:j].astype('float64'),sim[i:j].astype('float64')
                    sums += [a@a,b@b,(a-b)@(a-b)]
                obs.append(sums)
                start+=n
            expected=score['blocks'][-1]['recovered']['displacement']
            assert np.allclose(obs,expected,rtol=1e-9,atol=1e-23)
            s=np.array(obs).sum(axis=0)
            checks.append(dict(arm=arm,episode=ep+1,coordinates=start,rel=float(np.sqrt(s[2]/s[0]))))
    save(DATA/'checks'/'endpoints.json',checks)
if __name__=='__main__':main()
