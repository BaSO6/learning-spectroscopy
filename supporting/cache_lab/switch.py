"""Zero-training interventions on each learned reader; use identical event prefixes."""
import csv
import gzip
import json
import shutil
from pathlib import Path
import torch
from model import MemoryModel, HEADS, DIM, WIDTH, LATENT
from run import SEEDS, HEADER, build_eval, evaluate

ROOT=Path('results'); DEST=Path('switch')
SWITCHES={'full':['topk','local_block','mean_round','gqa2_avg','mqa1_avg','rank8_svd'], 'topk':['full'],'local_block':['full'],'mean_round':['full'], 'latent':['latent_topk'],'latent_topk':['latent']}


def change_mode(native, src):
    if src in ('gqa2_avg','mqa1_avg'):
        g=2 if src=='gqa2_avg' else 1
        layer=native.core.kv
        w=layer.weight.reshape(2,HEADS,DIM,WIDTH)
        tied=w.reshape(2,g,HEADS//g,DIM,WIDTH).mean(2).repeat_interleave(HEADS//g,dim=1)
        layer.weight.copy_(tied.reshape_as(layer.weight))
    elif src=='rank8_svd':
        w=native.core.kv.weight; u,s,vh=torch.linalg.svd(w.double(),full_matrices=False)
        w.copy_(((u[:,:LATENT]*s[:LATENT])@vh[:LATENT]).to(w.dtype))
    else:
        native.mode=src; native.core.mode=src


def main():
    torch.set_num_threads(1); torch.set_float32_matmul_precision('high'); ev=build_eval(); out=DEST/'runs'; out.mkdir(parents=True,exist_ok=True)
    for seed in SEEDS:
        for from_mode,to_modes in SWITCHES.items():
            parent=f's{seed}_{from_mode}'; ck=torch.load(ROOT/'runs'/f'{parent}.pt',weights_only=False)
            for to in to_modes:
                rid=f'{parent}_as_{to}'; path=out/f'{rid}.json'
                if path.exists(): continue
                m=MemoryModel(from_mode).cuda().eval();m.load_state_dict(ck['model']);m.requires_grad_(False)
                with torch.no_grad(): change_mode(m,to)
                rec,_=evaluate(m,rid,ev,out)
                path.write_text(json.dumps(dict(run_id=rid,seed=seed,trained_mechanism=from_mode,eval_operator=to,training_parent=parent,**rec),indent=2)); print(rid,rec['eval_acc'],flush=True)
    with gzip.open(DEST/'responses.csv.gz','wt',compresslevel=4,newline='') as dst:
        csv.writer(dst).writerow(HEADER)
        for part in sorted(out.glob('*.csv.gz')):
            with gzip.open(part,'rt') as src: next(src); shutil.copyfileobj(src,dst)
    fields=['run_id','seed','trained_mechanism','eval_operator','training_parent','eval_acc']
    with (DEST/'models.csv').open('w',newline='') as dst:
        wr=csv.writer(dst); wr.writerow(fields)
        for f in sorted(out.glob('*.json')):
            r=json.loads(f.read_text()); wr.writerow([r[k] for k in fields])
    print('COMPLETE',flush=True)

if __name__=='__main__': main()
