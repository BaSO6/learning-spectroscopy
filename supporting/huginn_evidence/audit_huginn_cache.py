"""Confirm that prefix K/V and cached-query routes obey the chosen backward span."""
import json
from unittest.mock import patch
import torch
import torch.nn.functional as F
from huginn_confirmation import PLAN, OUT, SimpleHuginnCache, make_model, forward_huginn_two_stage, dump, tensor, reset_rng

def main():
    model=make_model(711)
    raw=model.base_model.model
    tr=json.loads((OUT/'fixtures.json').read_text())['calibration'][0]
    pi,qi=tensor([tr['pids']]),tensor([tr['queries']['gt']])
    target=tensor([tr['ids']['new']])
    result={}; logits_by_k={}
    start=raw.config.n_layers_in_prelude; stride=raw.config.n_layers_in_recurrent_block
    for k in (2,8):
        captured=[]
        original=SimpleHuginnCache.update
        def capture(cache,ks,vs,block_idx):
            idx=int(block_idx)
            if start<=idx<start+8*stride and (idx-start)%stride==0:
                for v in (ks,vs):
                    if v.requires_grad:v.retain_grad()
                captured.append(((idx-start)//stride,ks,vs))
            return original(cache,ks,vs,block_idx)
        reset_rng(4813);model.zero_grad(set_to_none=True)
        with patch.object(SimpleHuginnCache,'update',capture):
            logits=forward_huginn_two_stage(raw,pi,qi,'full',(8-k,k))[0,-1].float()
        logits_by_k[k]=logits.detach().cpu()
        F.cross_entropy(logits[None],target).backward()
        values=[{'ut':ut,'grad_flags':[ks.requires_grad,vs.requires_grad],
                 'gradient_norms':[v.grad.detach().float().norm().item() if v.grad is not None else 0. for v in [ks,vs]]} for ut,ks,vs in captured]
        assert [v['ut'] for v in values]==list(range(8))*2
        for item in values:
            expected=item['ut']>=8-k
            assert all(x==expected for x in item['grad_flags'])
            assert all((x>0)==expected for x in item['gradient_norms'])
        result['K'+str(k)]=values
    result['max_abs_logit_same_state']=(logits_by_k[2]-logits_by_k[8]).abs().max().item()
    assert result['max_abs_logit_same_state']==0.
    dump(OUT/'cache_path_audit.json',result)
    print('CACHE_PATH_AUDIT_OK',flush=True)
if __name__=='__main__':main()
