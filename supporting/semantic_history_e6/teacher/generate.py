"""Generate fixed next-digit samples and preserve the Teacher-side replay transcript."""
from pathlib import Path
import json
import sys

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from teacher import data

STRENGTH = 1.0
SPLITS = ("dev", "test")
TEACHERS = 8
REPEATS = 12


def teacher_state(split, index):
    import core
    block = 0 if split == "dev" else 1
    return core.initial(7010123 + block*120013 + index*239,
                        71148131 + block*310019 + index*911)


def seed_for(split, index, repeat):
    return 820000023 + 10000019*(split == "test") + 31019*index + 701*repeat


def model_logits(state, x):
    weight = state[:24].reshape(4,6)
    hidden = torch.tanh(x @ weight.T + state[24:28])
    return hidden @ state[28:32]


def ptable(state):
    return model_logits(state, data.codes_to_features(torch.arange(64)).to(state)).sigmoid()


def draw(table, starts, uniforms):
    contexts, labels = [], []
    cur = starts.clone()
    for step in range(3):
        y = (uniforms[step] < table[cur]).long()
        contexts.append(cur)
        labels.append(y)
        cur = ((cur << 1) & data.MASK) | y
    return torch.stack(contexts), torch.stack(labels)


def sample(t0, t1, seed):
    g = torch.Generator().manual_seed(seed)
    starts = torch.randperm(64,generator=g)[:32]
    uniforms = torch.rand(3,32,generator=g,dtype=torch.float64)
    x,y = draw(t1,starts,uniforms)
    bx,by = draw(t0,starts,uniforms)
    sy = torch.stack([v[torch.randperm(32,generator=g)] for v in y])
    batch = {"D_raw":(x,y),"D_shuffle":(x,sy),"D_base":(bx,by)}
    # Student does not receive Teacher states, corpus metadata or the source trajectories.
    audit = dict(starts=[format(int(v),"06b") for v in starts],
                 raw_continuations=["".join(str(v) for v in row) for row in y.T.tolist()],
                 base_continuations=["".join(str(v) for v in row) for row in by.T.tolist()])
    return batch,audit


def exact_tree(tab):
    x = torch.arange(64).reshape(-1,1)
    mass = tab.new_ones(64,1)
    for _ in range(3):
        q = tab[x]
        mass = torch.stack([mass*(1-q),mass*q],-1).flatten(1)
        nxt = (x<<1) & data.MASK
        x = torch.stack((nxt,nxt|1),-1).flatten(1)
    return mass


def mutual_information(p):
    return float((p*(p.log()-p.mean(0).log())).sum(1).mean())


def normalized_count_vector(x,y):
    idx=(x.flatten()*2+y.flatten())
    return torch.bincount(idx,minlength=128).double()/idx.numel()


def store(path,obj):
    with path.open("x") as out:
        json.dump(obj,out,ensure_ascii=False,allow_nan=False,indent=2)


def generate():
    weight_path = ROOT.parent / "design.pt"
    params = torch.load(weight_path,weights_only=True,map_location="cpu")
    delta = params["delta"].detach().flatten()
    if delta.shape!=(32,):
        raise ValueError("Expected a frozen 32-parameter E offset")
    file_paths = [ROOT/"data.py",ROOT/"generate.py",ROOT/"protocol.md",ROOT.parent/"core.py",
                  weight_path]
    stats, log = [], []
    for split in SPLITS:
        output = {a:[] for a in data.ARMS}
        for i in range(TEACHERS):
            base = teacher_state(split,i).double()
            if base.ndim!=1:
                raise ValueError("Expected an unbatched initial state")
            target = base+delta.double()
            p0,p1=ptable(base),ptable(target)
            q0,q1=exact_tree(p0),exact_tree(p1)
            assert torch.allclose(q1.sum(1),torch.ones(64,dtype=torch.float64),atol=1e-12)
            stats.append(dict(split=split,teacher=i,initial=base.tolist(),prepared=target.tolist(),
                    first_token_mean_tv=float((p1-p0).abs().mean()),
                    three_token_mean_tv=float(.5*(q1-q0).abs().sum(1).mean()),
                    mi_base_nats=mutual_information(q0),mi_prepared_nats=mutual_information(q1),
                    kl_prepared_to_base_nats=float((q1*(q1.log()-q0.log())).sum(1).mean())))
            for j in range(REPEATS):
                seed=seed_for(split,i,j)
                corpora, seq = sample(p0,p1,seed)
                log.append(dict(split=split,teacher=i,repeat=j,seed=seed,**seq))
                for arm,(x,y) in corpora.items():
                    tokens=[format(int(s),"07b") for s in (2*x+y).flatten()]
                    data.verify_bank_line(tokens)
                    output[arm].append(" ".join(tokens))
        for arm,lines in output.items():
            path=ROOT/f"{arm}.{split}.txt"
            with path.open("x",encoding="ascii") as out:
                out.write("\n".join(lines)+"\n")
            file_paths.append(path)
    for name,obj in (("teacher-states.json",stats),("sequence-replay.json",log)):
        path=ROOT/name
        store(path,obj)
        file_paths.append(path)
    from os.path import relpath
    receipt=dict(files={relpath(f,ROOT):data.sha(f) for f in file_paths},
                 teachers_per_split=TEACHERS,banks_per_teacher=REPEATS,rows_per_bank=96,
                 suffix_per_prompt=3, token_temperature=1.0, empirical_sft_items=384)
    store(ROOT/"seal.json",receipt)
    print(data.sha(ROOT/"seal.json"))


if __name__=="__main__":
    torch.set_num_threads(1)
    generate()
