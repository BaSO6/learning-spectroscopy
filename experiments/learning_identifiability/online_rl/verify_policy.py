"""Independent numerical check of action sampling and the differentiated score."""
import numpy as np
import torch
from policy import Policy
from protocol import ARMS, DATA, load, save, design, uniforms
def verify(arm):
    p=Policy(arm)
    public=load(DATA/'public'/f'{arm}.json')
    max_log=0.
    for ep in range(6):
        rows=design(ep,0,'single')
        acts,probs=p.sample(rows,uniforms(ep,0,'single'))
        rec=public['single'][ep][0]
        assert acts==rec['actions'] and np.array_equal(probs, rec['probabilities'])
        with torch.no_grad():
            a=p.scores(rows,acts).cpu().numpy()
        max_log=max(max_log,float(np.max(np.abs(a-np.log(probs).sum(axis=1)))))
    assert max_log<1e-3
    save(DATA/'checks'/f'{arm}.json',dict(exact_replays=6*4,max_abs_score_log_probability_difference=max_log,start=p.start_hash))

if __name__=='__main__':
    import sys
    verify(sys.argv[1])
