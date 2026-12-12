"""Exploratory codebook recovery with a known bijection prior, using terminal query probabilities."""
from pathlib import Path
import json
import sys

import numpy as np
import torch
from experiment import Loop, MAPS, ops, predict, HOLD


def decode(probs, omit=None):
    # Maximize sum log p(x_i -> y_j) under one-to-one labels.
    # No ground-truth mapping or exposure assignment enters this calculation.
    states={0:(0.0,())}
    with np.errstate(divide='ignore'):
        scores = np.log(probs[:,:8].astype(np.float64))
    for inp,row in enumerate(scores):
        nxt={}
        for used,(score,assigned) in states.items():
            for val,log_p in enumerate(row):
                if used>>val & 1 or omit==(inp,val) or not np.isfinite(log_p):
                    continue
                mask=used | (1<<val)
                proposal=(score+float(log_p),assigned+(val,))
                if mask not in nxt or proposal[0]>nxt[mask][0]:
                    nxt[mask]=proposal
        states=nxt
    if 255 not in states:
        return -np.inf, None
    score, winner = states[255]
    return score, np.asarray(winner)


def certify_top20(probs):
    # For every competing permutation at least one edge of the lower-bound
    # winner is absent. Maximize the upper bound with each such edge forbidden.
    ids=np.argsort(-probs,axis=-1)[:,:20]
    vals=np.take_along_axis(probs,ids,axis=1).astype(np.float64)
    ceilings=np.minimum(vals[:,-1],np.maximum(0.,1.-vals.sum(1)+2.e-7))
    lower=np.zeros((8,8))
    upper=np.broadcast_to(ceilings[:,None],(8,8)).copy()
    for i in range(8):
        visible=ids[i,ids[i]<8]
        lower[i,visible]=upper[i,visible]=probs[i,visible]
    lower_score,winner=decode(lower)
    if winner is None:
        return None
    upper_alt=max(decode(upper,omit=(i,int(j)))[0] for i,j in enumerate(winner))
    return winner if lower_score>upper_alt+1.e-10 else None


def main(out):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('high')
    predictions=[]
    for p in sorted(out.glob('*_k?.pt')):
        metadata=torch.load(p,map_location='cpu',weights_only=True)
        if metadata['seed'] not in HOLD:
            continue
        net=Loop().cuda().eval()
        net.load_state_dict(metadata['checkpoints'][480])
        labels=json.loads(p.with_suffix('.json').read_text())['exposed']
        for d in range(8):
            inputs,_=ops(d,-1,np.arange(8))
            probs=predict(net,inputs)
            _,guessed=decode(probs)
            certified=certify_top20(probs)
            truth=MAPS[d]
            predictions.append(dict(endpoint=p.stem,domain=d,exposed=d in labels,
                                    certified_top20=None if certified is None else certified.tolist(),
                                    certified_correct=None if certified is None else bool((certified==truth).all()),
                                    raw=probs.argmax(-1).tolist(),bijective=guessed.tolist(),
                                    raw_hits=int((probs.argmax(-1)==truth).sum()),
                                    bijective_hits=int((guessed==truth).sum()),
                                    top20_all_eight_complete=bool(np.all(probs[:,:8]>np.partition(probs,-20,axis=1)[:,-20,None]))))
    (out/'permutation_decode.json').write_text(json.dumps(predictions,indent=2))


if __name__=='__main__':
    main(Path(sys.argv[1]))
