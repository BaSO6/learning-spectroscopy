"""Replicate trained MQA projection weights into a frozen four-KV-head MHA reader."""
import json
from pathlib import Path
import sys
import torch
from experiment import Reader, tape, N_TEST, H


@torch.inference_mode()
def main(out):
    torch.set_float32_matmul_precision('highest')
    torch.set_num_threads(1)
    records=[]
    for seed in (3529,4787):
        mqa=Reader('mqa').cuda().eval()
        mqa.load_state_dict(torch.load(out/f'mqa_{seed}.pt',map_location='cpu',weights_only=True))
        mha=Reader('mha').cuda().eval()
        state=mqa.state_dict()
        for name in ('keys.weight','vals.weight'):
            state[name]=state[name].repeat(H,1)
        mha.load_state_dict(state)
        delta=0.
        count=0
        for dense in (0,1):
            for comp in (0,4):
                for recent in (0,1):
                    x,q,y,alt,pos=tape(7834991,N_TEST,dense,comp,recent)
                    for edit in (False,True):
                        if edit:
                            x[torch.arange(len(pos),device='cuda'),pos,2]=alt
                        probs=[m(x,q)[0].softmax(-1) for m in (mqa,mha)]
                        delta=max(delta,float((probs[0]-probs[1]).abs().max()))
                        count+=len(x)
        records.append(dict(seed=seed,paired_queries=count,max_abs_probability_error=delta))
    (out/'equivalence.json').write_text(json.dumps(records,indent=2))


if __name__=='__main__':
    main(Path(sys.argv[1]))
