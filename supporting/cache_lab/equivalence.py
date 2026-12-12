"""Realize each trained grouped-head or low-rank reader in a dense MHA model."""
import csv
import json
import os
from pathlib import Path
import torch
from model import MemoryModel, HEADS, DIM, WIDTH
from run import SEEDS, build_eval


def dense_copy(source):
    dst=MemoryModel('full').to(device=source.core.q.weight.device,dtype=source.core.q.weight.dtype)
    st=source.state_dict(); dst_s=dst.state_dict()
    with torch.no_grad():
        for k,v in dst_s.items():
            if k!='core.kv.weight':
                v.copy_(st[k])
        kv=source.core.kv.weight
        if source.mode=='latent':
            kv=kv@source.core.down.weight
        groups=source.core.groups
        projected=kv.reshape(2,groups,DIM,WIDTH).repeat_interleave(HEADS//groups,dim=1).reshape(2*HEADS*DIM,WIDTH)
        dst.core.kv.weight.copy_(projected)
    return dst.eval()


def score(source,ev):
    dst=dense_copy(source); maxdiff=0.; disag=0; n=0
    with torch.inference_mode():
        for x,_ in ev:
            orig=source(x).softmax(-1); new=dst(x).softmax(-1)
            maxdiff=max(maxdiff,(orig-new).abs().max().item()); disag+=(orig.argmax(-1)!=new.argmax(-1)).sum().item(); n+=len(x)
    return {'n':n,'max_abs_prob_diff':maxdiff,'argmax_disagreements':disag}


def main():
    root=Path('results'); ev=build_eval(); rows=[]
    torch.set_num_threads(1)
    for seed in SEEDS:
        for m in ('mqa','gqa','latent'):
            src=MemoryModel(m).cuda().eval()
            ck=torch.load(root/'runs'/f's{seed}_{m}.pt',weights_only=False)
            src.load_state_dict(ck['model'])
            torch.set_float32_matmul_precision('high'); fp32=score(src,ev)
            fp64=score(src.double(),ev)
            rec={'trained':m,'instantiated':'full','seed':seed,'fp32_tf32':fp32,'fp64':fp64}
            rows.append(rec);print(rec,flush=True)
    dest=root/'dense_equivalence.json'; tmp=dest.with_suffix('.tmp'); tmp.write_text(json.dumps(rows,indent=2)); os.replace(tmp,dest)

if __name__=='__main__': main()
