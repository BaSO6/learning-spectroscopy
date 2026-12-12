"""Positive implementation control: force every eligible route away from the edited record."""
import json
from pathlib import Path
import sys
import torch
from experiment import Reader, tape, N_TEST, OLD


@torch.inference_mode()
def main(out):
    torch.set_float32_matmul_precision('highest')
    x,q,y,alt,pos=tape(7834991,N_TEST,1,4,0)
    rows=torch.arange(N_TEST,device='cuda')
    altered=x.clone()
    altered[rows,pos,2]=alt
    records=[]
    for seed in (3529,4787):
        for family in ('csa','dsa'):
            net=Reader(family).cuda().eval()
            net.load_state_dict(torch.load(out/f'{family}_{seed}.pt',map_location='cpu',weights_only=True))
            size,k=(OLD//4,2) if family=='csa' else (24,4)
            candidate=torch.arange(size,device='cuda')[None,:].expand(N_TEST,-1).clone()
            block=(pos//4)[:,None]
            invalid=(candidate==block)|(candidate==block+1) if family=='csa' else candidate==pos[:,None]
            # Deterministic eligible set independent of the edited value.
            forced=candidate.masked_fill(invalid,size).topk(k,largest=False).values
            assert (forced<size).all()
            p=net(x,q,forced=forced)[0].softmax(-1)
            p2=net(altered,q,forced=forced)[0].softmax(-1)
            records.append(dict(seed=seed,family=family,forced_exclusions=N_TEST,
                                max_abs_probability_change=float((p-p2).abs().max())))
    (out/'forced_exclusion.json').write_text(json.dumps(records,indent=2))


if __name__=='__main__':
    main(Path(sys.argv[1]))
