"""Frozen word-generating branch in the Student forward pass, scored by future interventions."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
MAIN = HERE.parent / "main"
sys.path.insert(0, str(MAIN))
import model as physical

WORDS = ("〈始〉", "低段", "上升", "下降", "近乎不变", "证据不足", "，", "高段", "。", "〈终〉")
BOS, LOW, UP, DOWN, FLAT, UNCERTAIN, COMMA, HIGH, PERIOD, EOS = range(len(WORDS))
ACTIONS = torch.tensor([-.83, -.29, .17, .79])
COARSE = torch.tensor([0, 2, 4, 6, 8])
FUTURE_PAIRS = torch.tensor([[-.83, -.29], [.17, .79]])


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, data):
    with Path(path).open("x") as output:
        json.dump(data, output, ensure_ascii=False, indent=2, allow_nan=False)


def stats(ds):
    z = torch.from_numpy(ds["z"]).float()
    y = torch.from_numpy(ds["curve"]).float()
    return dict(mean=z.mean(0), sd=z.std(0).clamp_min(.01), cutoff=torch.quantile(z[:, :4], torch.tensor([1/3, 2/3]), dim=0),
                tau=(.03*(y[:, 8]-y[:, 0]).abs().median(0).values).clamp_min(1e-6))


def dataset(ds):
    return {k:torch.from_numpy(ds[k]).float() for k in ("z","curve","actions")}


def labels_from_change(change, tolerance):
    return torch.where(change > tolerance, UP, torch.where(change < -tolerance, DOWN, FLAT))


def train_batch(data, constants, n, gen):
    z, curve, actions = [data[k] for k in ("z","curve","actions")]
    i = torch.randint(len(z), (n,), generator=gen)
    j = torch.randint(4,(n,), generator=gen)
    domain = torch.randint(2, (n,), generator=gen)
    # Distinct, positive-length intervals on either side of zero, all on the half-unit grid.
    options = torch.tensor([[0,2],[2,4],[0,4],[4,6],[6,8],[4,8]])
    pair_ids = torch.stack((torch.randint(3,(n,),generator=gen),3+torch.randint(3,(n,),generator=gen)),1)
    kk = options[pair_ids]
    delta = curve[i[:,None],kk[:,:,1],j[:,None]]-curve[i[:,None],kk[:,:,0],j[:,None]]
    answer = labels_from_change(delta, constants["tau"][j,None])
    level = z[i,j]
    limits = constants["cutoff"]
    twin = torch.where(level<limits[0,j], DOWN, torch.where(level>limits[1,j], UP, UNCERTAIN))
    answer = torch.where(domain[:,None].bool(),twin[:,None],answer)
    return z[i], j, actions[kk], domain, answer


def target(answer):
    n=len(answer)
    constant=lambda x: torch.full((n,),x,dtype=torch.long)
    return torch.stack((constant(LOW),answer[:,0],constant(COMMA),constant(HIGH),answer[:,1],constant(PERIOD),constant(EOS)),1)


class LanguageStudent(nn.Module):
    """Uses only public numeric inputs through the endpoint model and an action-description query."""
    def __init__(self, constants, read_endpoint):
        super().__init__()
        self.register_buffer("center", constants["mean"])
        self.register_buffer("scale", constants["sd"])
        self.read_endpoint=read_endpoint
        self.context = nn.Sequential(nn.Linear(15,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU(),nn.Linear(64,len(WORDS)))
        self.pos = nn.Parameter(torch.zeros(7,len(WORDS)))
        self.transition = nn.Embedding(len(WORDS),len(WORDS))
        nn.init.zeros_(self.transition.weight)

    def compute(self,z,j,interval,domain,teacher=None):
        n=len(z)
        norm=(z-self.center)/self.scale if self.read_endpoint else torch.zeros_like(z)
        context=torch.cat((norm,F.one_hot(j,4).float(),domain[:,None].float()),1)[:,None].expand(-1,2,-1)
        meaning = self.context(torch.cat((context,interval),dim=2))
        # Both clauses share the same action-meaning map and learned previous-word transitions.
        previous = torch.full((n,),BOS,dtype=torch.long)
        output=[]
        for t in range(7):
            x=self.pos[t]+self.transition(previous)
            if t==1 or t==4:
                x=x+meaning[:,int(t==4)]
            output.append(x)
            previous=x.argmax(1) if teacher is None else teacher[:,t]
        return torch.stack(output,1)

    def forward(self,theta,j,interval,domain):
        own_logits=physical.logits(theta,physical.PROBES)
        return self.compute(own_logits,j,interval,domain)


def fit():
    train=dataset(np.load(MAIN/"train.npz",allow_pickle=False))
    valid=dataset(np.load(MAIN/"valid.npz",allow_pickle=False))
    constants=stats(np.load(MAIN/"train.npz",allow_pickle=False))
    output={"constants":constants}
    history={}
    for flag in (True,False):
        torch.manual_seed(611893)
        net=LanguageStudent(constants,flag)
        opt=torch.optim.AdamW(net.parameters(),lr=.008,weight_decay=.0001)
        gen=torch.Generator().manual_seed(443071)
        v=train_batch(valid,constants,4096,torch.Generator().manual_seed(846781))
        best_loss=float("inf")
        trace=[]
        for t in range(651):
            if t%50==0:
                with torch.no_grad():
                    y=target(v[-1])
                    score=net.compute(*v[:-1],teacher=y)
                    val=float(F.cross_entropy(score.flatten(0,1),y.flatten()))
                trace.append([t,val])
                if val<best_loss:
                    best_loss=val
                    output[str(flag)]={k:a.clone().detach() for k,a in net.state_dict().items()}
            if t==650: break
            batch=train_batch(train,constants,256,gen)
            y=target(batch[-1])
            pred=net.compute(*batch[:-1],teacher=y)
            opt.zero_grad()
            F.cross_entropy(pred.flatten(0,1),y.flatten()).backward()
            opt.step()
        history[str(flag)]=trace
    if (HERE/"frozen.pt").exists():
        raise FileExistsError("Developer stage already frozen.")
    torch.save(output,HERE/"frozen.pt")
    write(HERE/"validation.json",history)
    files=[HERE/i for i in ("protocol.md","language.py","evaluate.py","frozen.pt","validation.json")]
    files += [MAIN/i for i in ("train.npz","valid.npz","model.py")]
    write(HERE/"freeze.json", {str(f.relative_to(HERE.parent)):sha(f) for f in files})
    print("Language heads frozen. tau",constants["tau"],flush=True)


def published_heads():
    freeze=json.loads((HERE/"freeze.json").read_text())
    assert all(sha(HERE.parent/p)==v for p,v in freeze.items())
    model=torch.load(HERE/"frozen.pt",weights_only=True)
    heads=[]
    for flag in (True,False):
        net=LanguageStudent(model["constants"],flag)
        net.load_state_dict(model[str(flag)]);net.eval()
        heads.append(net)
    return model["constants"],heads


def predict(z,heads):
    n=len(z); records=[]
    j=torch.arange(4).tile((n,))
    zz=torch.from_numpy(z).float().repeat_interleave(4,0)
    for twin in (0,1):
        sequence=[]; probabilities=[]
        for net in heads:
            pieces=[]
            with torch.no_grad():
                for k in range(0,len(zz),256):
                    pb=zz[k:k+256]
                    l=net.compute(pb,j[k:k+256],FUTURE_PAIRS.expand(len(pb),-1,-1),torch.full((len(pb),),twin))
                    pieces.append(l.softmax(-1))
            pred=torch.cat(pieces,0)
            sequence.append(pred.argmax(-1).reshape(n,4,7).numpy())
            probabilities.append(pred[:,[1,4]].reshape(n,4,2,-1).numpy())
        records.append((np.stack(sequence),np.stack(probabilities)))
    return np.stack([r[0] for r in records]),np.stack([r[1] for r in records])


def submit():
    const,heads=published_heads()
    path=MAIN/"test-public.npz"
    with np.load(path,allow_pickle=False) as exposed:
        ids=exposed["id"]
        words,probs=predict(exposed["z"],heads)
    if (HERE/"prediction-seal.json").exists(): raise FileExistsError("Already submitted")
    np.savez_compressed(HERE/"forecasts.npz",id=ids,words=words,probabilities=probs,actions=ACTIONS.numpy(),vocabulary=np.array(WORDS))
    write(HERE/"prediction-seal.json",dict(public_inputs=sha(path),wordheads=sha(HERE/"freeze.json"),forecasts=sha(HERE/"forecasts.npz"),
         dimensions="domain[original,twin], readout[endpoint,null], row, public probe, word position. Both twins receive identical predictions.",
         n_models=len(ids),n_native_sentences=8*len(ids)))
    print("Predictions sealed",len(ids),flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    if sys.argv[1]=="fit": fit()
    elif sys.argv[1]=="submit": submit()
    else: raise ValueError(sys.argv[1])
