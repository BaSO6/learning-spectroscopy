"""Replay a declared subset using E2's single-sequence autoregressive entry points."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parents[1]/"semantic_history_e2"))
from experiment import E1, core, e1, trajectory, add_reader

E2=E1.parent/"semantic_history_e2"
torch.set_num_threads(1)
records=json.loads((ROOT/"records.json").read_text())
steps=json.loads((ROOT/"selection.json").read_text())["steps"]
count=0
delta=0.
for init in (501,541):
    model=core.make_model(init)
    saved=torch.load(E2/f"checkpoint-{init}.pt",weights_only=True)
    for a in ("plain","prepared"):
        prep=saved["prep"] if a=="prepared" else None
        start=e1.add(saved["base"],prep) if prep else saved["base"]
        reader=torch.load(ROOT/f"candidate-{init}-{a}-{steps[a]}.pt",weights_only=True)
        for seed in (852000,852031):
            for c in (0,1):
                for second in (0,1):
                    path=trajectory.trace(model,start,seed,bool(c),(0,64),second_coupled=bool(second))
                    for length,st in path.items():
                        r=next(o for o in records[str(init)][a][str(length)]
                               if (o["episode"],o["first"],o["second"])==(seed,c,second))
                        end=add_reader(st,reader,prep)
                        with torch.no_grad():
                            z=e1.answer_scores(model,end).log_softmax(-1).double().numpy()
                            delta=max(delta,float(np.max(np.abs(z-np.array(r["logp"])))))
                            for q in (0,1):
                                if e1.in_words(e1.greedy(model,end,q))!=r["generation"][q]:
                                    raise ValueError(f"Greedy generation mismatch at {init,a,seed,c,second,length,q}")
                                count+=1
if delta>1e-4:
    raise ValueError(f"Candidate log probability difference exceeded replay tolerance: {delta}")
result={"passed":True,"single_sequence_answers_replayed":count,
        "largest_absolute_candidate_log_probability_error":delta,"tolerance":1e-4}
(ROOT/"native_replay.json").write_text(json.dumps(result,indent=2)+"\n")
print(result)
