"""Reference equivalence and causal future edit checks, separate from geometry scoring."""
import json
from pathlib import Path

import torch

from reference.model import MemoryModel
from run import new_model


@torch.inference_mode()
def main():
    base=Path(__file__).parent
    torch.manual_seed(1725)
    torch.set_float32_matmul_precision('highest')
    tokens=torch.stack([torch.randint(n,(6,39),device='cuda') for n in (5,9,17,4)],dim=-1)
    ref=MemoryModel('local_block').cuda().eval()
    new=new_model(dict(mode='mean',spans=[4],window=8,phase=0)).eval()
    new.load_state_dict(ref.state_dict())
    reference_err=float((ref(tokens)-new(tokens)).abs().max())
    diagnostics={}
    for s in json.loads((base/'sealed_manifest.json').read_text())['truth']:
        if s['mode'] in diagnostics:
            continue
        m=new_model(s).eval()
        xx=tokens.clone()
        xx[:,21:,2]=(xx[:,21:,2]+3)%17
        def states(v):
            h=sum(emb(v[:,:,i]) for i,emb in enumerate(m.embed))
            for _ in range(3):
                h=m.core(h)
            return h[:,:21]
        diagnostics[s['mode']]=float((states(xx)-states(tokens)).abs().max())
    report=dict(reference_mean_B4_W8_phase0_max_logit_error=reference_err,
                future_edit_max_past_state_change=diagnostics)
    assert reference_err<2e-5 and max(diagnostics.values())<1.e-5,report
    (base/'path_checks.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
