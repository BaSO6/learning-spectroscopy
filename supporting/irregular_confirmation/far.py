import csv
import json
import os
from pathlib import Path
import sys
import numpy as np
import torch
from fixtures import fixture
from infer import fields,pattern

here=Path(__file__).resolve().parent
previous=Path(os.environ.get('POSITION_REFERENCE',here.parent/'position_confirmation'))
sys.path.insert(0,str(previous))
from run import new_model
from reference.measure import eval_cell

def main():
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('high')
    manifest=json.loads((here/'sealed_manifest.json').read_text())['held']
    matched={r['endpoint']:r for r in json.loads((here/'inference.json').read_text())['rows']}
    target=here/'far_records'
    target.mkdir(exist_ok=True)
    summary=[]
    for truth in manifest:
        rid=truth['endpoint']
        model=new_model(truth).eval()
        model.load_state_dict(torch.load(here/'checkpoints'/f'{rid}.pt',weights_only=True)['model'])
        path=target/f'{rid}.csv'
        with path.open('w') as f:
            w=csv.writer(f)
            w.writerow(['split','n','d','gap','ii','ij','ji','jj','p_correct'])
            for n in range(94,193):
                for d in (9,17,25):
                    xx,yy=fixture(n,d,1)
                    # Same 24 trials, in two 12-trial sub-batches to reduce max GPU memory.
                    xx=xx.reshape(6,24,n+2,4)
                    results=[]
                    for offset in (0,12):
                        bx=xx[:,offset:offset+12].reshape(-1,n+2,4)
                        inputs=(torch.as_tensor(bx,device='cuda'),torch.as_tensor(yy[offset:offset+12],device='cuda'))
                        results.append(eval_cell(model,inputs))
                    w.writerow(['far',n,d,1]+np.mean(results,axis=0).tolist())
        ns,ds,y=fields(path,'far',1)
        scores=[]
        for winner in matched[rid]['winners']:
            p=winner['period']
            bits=sum(1<<x for x in winner['boundaries'])
            x=pattern(ns,ds,(p,bits),winner['window'],1)
            scores.append(1-((y-winner['slope']*x)**2).sum()/max(1.e-12,(y*y).sum()))
        summary.append(dict(endpoint=rid,far_r2_lower=min(scores),far_r2_upper=max(scores)))
        (here/'far_results.json').write_text(json.dumps(summary,indent=2))
        print(rid,round(min(scores),3),flush=True)

if __name__=='__main__':
    main()
