"""Export the trained event benchmark into paired JSONL plus a reversible text rendering."""
import argparse
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'cache_lab'))
from cases import training

spec=importlib.util.spec_from_file_location('position_probe',ROOT/'mechanism_study/position_transfer/measure.py')
probe=importlib.util.module_from_spec(spec);spec.loader.exec_module(probe)

def render(events):
    row=events.tolist()
    def name(e):return f"r{e[0]*8+e[1]:02d}"
    lines=[f"SET {name(e)} {chr(65+e[2])}" for e in row[:-2]]
    slot=row[-2][2]
    if slot<16: lines.append(f"SLOT {chr(65+slot)}")
    query=row[-1]
    lines.append(f"READ {'NEW' if query[3]==3 else 'OLD'} {name(query)} =")
    return "\n".join(lines)


def write(f,row): f.write(json.dumps(row,separators=(',',':'))+'\n')


def main():
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);args=p.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    rng=np.random.default_rng(1101+11500)
    count=0
    with gzip.open(args.out/'train_events.jsonl.gz','wt',compresslevel=5) as f:
        for _ in range(640):
            x,y=training(rng,80)
            for tape,label in zip(x,y):
                write(f,dict(id=count,prompt=render(tape),answer=chr(65+int(label))))
                count+=1
    cases=0
    with gzip.open(args.out/'paired_positions.jsonl.gz','wt',compresslevel=5) as f:
        for split,ns,ds in [('fit',probe.TRAIN_N,probe.TRAIN_D),('heldout',probe.TEST_N,probe.TEST_D)]:
            for n in ns:
                for d in ds:
                    x,_=probe.fixture(n,d);x=x.reshape(2,3,32,n+2,4)
                    for trial in range(32):
                        prompt=render(x[0,0,trial]);lines=prompt.splitlines()
                        row=dict(id=f'{split}-{n}-{d}-{trial}',split=split,n=n,d=d,
                                 history=lines[:-1],first_edit=n-d-2,second_edit=n-d-1,
                                 replacement=chr(65+int(x[0,1,trial,n-d-2,2])),
                                 questions=[render(x[q,0,trial]).splitlines()[-1] for q in (0,1)])
                        # Round trip the six intervention inputs back into the exact direct rendering.
                        for q in (0,1):
                            for edit,src in enumerate((None,row['first_edit'],row['second_edit'])):
                                hist=list(row['history'])
                                if src is not None:
                                    hist[src]=hist[src].rsplit(' ',1)[0]+' '+row['replacement']
                                assert '\n'.join(hist+[row['questions'][q]])==render(x[q,edit,trial])
                        write(f,row);cases+=1
    counts={'training_examples':count,'paired_histories':cases,'queries_per_history':6,
            'answer_alphabet':'ABCDEFGHIJKLMNOP','dataset_seed':1101,
            'sha256':{f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in args.out.glob('*.gz')}}
    (args.out/'manifest.json').write_text(json.dumps(counts,indent=2))


if __name__=='__main__':main()
