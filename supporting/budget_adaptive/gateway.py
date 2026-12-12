"""Offline API simulator; expose only queried observations, never full arrays to the selector."""
import numpy as np


class Replay:
    def __init__(self,path,metadata):
        self.source=np.load(path)
        self.address={(x['n'],x['d']):i for i,x in enumerate(metadata)}
        self.log={'greedy':set(),'top5':set()}
        self._probs=None
        self._tokens=None

    def query(self,channel,n,d,trial):
        keys={(n,d,trial,q,e) for q in range(2) for e in range(3)}
        assert not self.log[channel].intersection(keys)
        self.log[channel].update(keys)
        i=self.address[n,d]
        if channel=='greedy':
            if self._tokens is None:
                self._tokens=self.source['greedy']
            return self._tokens[i,:,:,trial].copy()
        if self._probs is None:
            self._probs=self.source['prob']
        # Compressed storage transports full arrays internally; only the six requested
        # rows are converted to their actual top-five IDs/probabilities.
        rows=self._probs[i,:,:,trial,:]
        ids=np.argsort(-rows,axis=-1,kind='stable')[...,:5]
        return ids,np.take_along_axis(rows,ids,axis=-1).astype(float)

    def cost(self):
        a,b=self.log.values()
        assert len(a)==len(b)==1548 and len(a|b)<=1980
        return dict(greedy=len(a),top5=len(b),combined_unique=len(a|b),common=len(a&b))
