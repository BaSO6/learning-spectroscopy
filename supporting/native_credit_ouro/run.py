"""Controlled native credit transfer in a single pretrained Ouro checkpoint.
Two independent stages. All preparation uses ordinary token cross entropy.
"""
import argparse, hashlib, itertools, json, math, os
from pathlib import Path
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from pilot import make_cases

BITS=list(itertools.product((-1,1),repeat=3))
AXES=[(0,),(1,),(2,),(0,1),(0,2),(1,2),(0,1,2)]
H=np.array([[np.prod([b[i] for i in s]) for s in AXES] for b in BITS],dtype=float)
ORD=[len(s) for s in AXES]
TOPICS=['answer','work','brevity']
TAGS=['amber','blue','coral','green','jade','ochre','ruby','violet']
NAMES=['ordinary','balance','soft','orders','recode','duplex','balanced_recode']
# These are development and validation questions; no final arms or judges enter preparation.
PREP=[(2,3),(3,4),(3,5),(4,4),(3,6),(4,5)]
DEV=((4,7),(6,8))
TEST=((7,9),[(6,7),(8,9)])
ETA=0.001
PREP_STEPS=36
PREP_LR=0.00007

def save_json(path,value):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,indent=2))
    os.replace(tmp,path)

def process(text):
    return str(text)

def tagged(cases,enabled=True):
    if not enabled: return cases
    # A public deterministic identifier of the attribute cell, common to all arms.
    # This is used only in the labelled sensitivity check, never in the main benchmark.
    return [(p,s+' Card '+TAGS[i]+'.',q+' Card '+TAGS[i]+':') for i,(p,s,q) in enumerate(cases)]

class Runner:
    def __init__(self,cli):
        self.cli=cli
        self.model=AutoModelForCausalLM.from_pretrained(cli.model,torch_dtype=torch.float32,trust_remote_code=True).cuda().eval()
        self.model.requires_grad_(False)
        self.tok=AutoTokenizer.from_pretrained(cli.model,trust_remote_code=True)
        self.param=self.model.model.layers[-1].self_attn.o_proj.weight
        self.param.requires_grad_(True)
        self.initial=self.param.detach().clone()
        self.codes={}
        for s in [' Yes',' No',' A',' B']:
            tok=self.ids(s)
            assert len(tok)==1
            self.codes[s]=tok[0]
        self.pos=self.codes[' Yes']; self.neg=self.codes[' No']
        self.H=torch.tensor(H,dtype=torch.float32,device='cuda')
    def ids(self,text):return self.tok.encode(text,add_special_tokens=False)
    def last(self,texts):
        rows=[self.ids(t) for t in texts]
        ids=torch.full((len(rows), max(map(len,rows))),self.tok.eos_token_id,dtype=torch.long,device='cuda')
        lens=torch.tensor([len(r) for r in rows],device='cuda')
        for i,r in enumerate(rows):ids[i,:len(r)]=torch.tensor(r,device='cuda')
        # With right padding all tokens at/before each requested position see the same causal prefix.
        logits=self.model(input_ids=ids,use_cache=False).logits
        return logits[torch.arange(len(rows),device='cuda'),lens-1]
    def roll(self,case):
        pre,ans,_=case
        ix=self.ids(pre+ans); n=len(self.ids(pre))
        assert ix[:n]==self.ids(pre)
        ids=torch.tensor([ix],device='cuda')
        lg=self.model(input_ids=ids,use_cache=False).logits[:,n-1:-1]
        return lg.log_softmax(-1).gather(2,ids[:,n:,None]).sum()
    def read(self,cases,with_grad=False):
        with torch.set_grad_enabled(with_grad):
            lg=self.last([''.join(c) for c in cases]); f=lg[:,self.pos]-lg[:,self.neg]
            gs=None
            if with_grad:
                gs=torch.stack([torch.autograd.grad(v,self.param,retain_graph=i+1<len(cases))[0].flatten().detach() for i,v in enumerate(f)])
            return f.detach().cpu().numpy(),lg.argmax(-1).detach().cpu().numpy(),gs
    def scores(self,cases):
        return torch.stack([torch.autograd.grad(self.roll(c),self.param)[0].detach().flatten() for c in cases])
    def ordinary(self,items):
        with torch.no_grad():
            xs=[]
            for a,b in items:
                p=f"What is {a} times {b}?\nAnswer:"; ans=f" {a*b}"
                pref=self.ids(p); ids=self.ids(p+ans)
                tokens=[]; nll=0
                for j in range(len(pref),len(ids)):
                    i=torch.tensor([ids[:j]],device='cuda')
                    lg=self.model(input_ids=i,use_cache=False,logits_to_keep=1).logits[:,-1]
                    tokens.append(int(lg.argmax(-1))); nll-=float(lg.log_softmax(-1)[0,ids[j]])
                xs.append({'exact':tokens==ids[len(pref):],'nll':nll})
        return xs
    def example(self,kind,idx,step,mode):
        a,b=PREP[(idx+step)%len(PREP)]
        cell=(idx+step)%8
        # Balanced 8-sample batch: all cells; rotate question assignment across steps.
        a,b=PREP[(step+idx//3)%len(PREP)]
        c=make_cases(a,b, bool(step%2))[cell]
        p,s,q=c; co=''.join(c)
        if kind=='ordinary':
            if step%2:
                P=f"Compute {a} times {b}. Answer:"
                return P,self.ids(' '+str(a*b))[0]
            return p,self.ids(p+s)[len(self.ids(p))]
        if kind=='balance':
            # Counterbalanced exact same input/target pair (both classes emitted equally in expectation).
            return co, (self.pos,self.neg)
        if kind=='bridge':
            # Semantic attributes receive auxiliary truth-table labels, never a hidden judge.
            k=(step//2+idx)%7
            name=' and '.join(TOPICS[i] for i in AXES[k])
            flag=H[cell,k]>0
            return p+s+'\nIs the signed parity of '+name+' positive?', self.pos if flag else self.neg
        if kind=='code':
            return p+s+'\nIndex key:', self.ids(' '+TAGS[cell])[0]
        if kind=='native':
            # Prepare neutral cross-vocabulary correspondences in both directions.
            k=(step//3)%7
            t=bool(H[cell,k]>0); A=' A' if t else ' B'
            return (p+s+'\nArchive this example under rule '+str(k+1)+'. File:',self.codes[A])
        if kind=='paired':
            k=(step//3)%7; t=bool(H[cell,k]>0)
            return p+s+'\nArchive this example under rule '+str(k+1)+'. Eligible?',self.pos if t else self.neg
        raise ValueError(kind)
    def prepare(self,name):
        sched={
            'ordinary':['ordinary'],
            'balance':['ordinary','balance'],
            'soft':['balance','balance','ordinary','balance'],
            'orders':['balance','bridge','ordinary','bridge'],
            'recode':['balance','code','ordinary','code'],
            'duplex':['native','paired','ordinary','balance','native','paired','balance','balance'],
            'balanced_recode':['balance','bridge','code','balance','ordinary','balance']
        }[name]
        with torch.no_grad():self.param.copy_(self.initial)
        opt=torch.optim.AdamW([self.param],lr=PREP_LR,weight_decay=.0)
        for k in range(PREP_STEPS):
            pairs=[self.example(sched[k%len(sched)],i,k,name) for i in range(8)]
            lg=self.last([p for p,y in pairs]).log_softmax(-1)
            # Exactly the CE of equal multiplicity duplicated targets; all use 8 prefixes × 2 supervised tokens.
            target=[(y,y) if isinstance(y,int) else y for p,y in pairs]; target=torch.tensor(target,device='cuda')
            loss=-lg.gather(1,target).mean();opt.zero_grad();loss.backward();opt.step()
    def geometry(self,tr,te):
        g=self.scores(tr); f,p,j=self.read(te,True); K=j@g.T; S=(K@self.H/8).double()
        T=self.H.double().T@S/8
        C=self.H.T@g/8
        gram=(C@C.T).double()
        mean_cos=torch.mean(torch.sum(j*g,dim=1)/(j.norm(dim=1)*g.norm(dim=1)+1e-12))
        return {'S':S.cpu().numpy(),'T':T.cpu().numpy(),'gram':gram.cpu().numpy(),'prior':f.tolist(),'prior_rms':float(np.mean(f**2)**.5),'cos':float(mean_cos),'write_min':float(torch.linalg.eigvalsh(gram)[0])}
    def develop(self):
        rows={}
        for name in NAMES:
            self.prepare(name)
            v=self.geometry(make_cases(*DEV[0]),make_cases(*DEV[1]))
            if name==NAMES[0]:
                c=max(.01,np.linalg.norm(v['S'])/math.sqrt(56))
            v['objective']=float(np.mean((v['S']-c*H)**2)); v['aligned']=[float(a) for a in np.diag(v['T'])]
            for s in ['S','T','gram']:v[s]=v[s].tolist()
            rows[name]=v
            torch.save(self.param.detach().cpu(), self.cli.out/(name+'.pt'))
            print('DEV',name,v['objective'],v['cos'],v['write_min'],v['prior_rms'],flush=True)
            save_json(self.cli.out/'develop.json',rows)
        candidate=NAMES
        arms={'A':'ordinary','B':'balance',
              'C':max(candidate,key=lambda k:rows[k]['cos']),
              'D':max(candidate,key=lambda k:rows[k]['write_min']),
              'E':min(candidate,key=lambda k:rows[k]['objective'])}
        save_json(self.cli.out/'freeze.json',{'arms':arms,'c':c,'criteria':'C=mean cosine D=min write eig E=mean squared eight native role responses vs cH; A ordinary, B balanced','eta':ETA,'prep_steps':PREP_STEPS,'trainable':'whole last o_proj','sha':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
        print('FREEZE',arms,flush=True)
    def common(self,steps):
        opt=torch.optim.SGD([self.param],lr=3e-5)
        for t in range(steps):
            pairs=[self.example('ordinary',i,100+t,'') for i in range(2)]
            lg=self.last([p for p,y in pairs])
            loss=torch.nn.functional.cross_entropy(lg,torch.tensor([y for p,y in pairs],device='cuda'));opt.zero_grad();loss.backward();opt.step()
    def final(self):
        spec=json.loads((self.cli.out/'freeze.json').read_text())
        assert spec['sha']==hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        rng=np.random.default_rng(1271551)
        axes=[np.eye(7)[i] for i in range(7)]
        composite=np.array([0,0,0,0,0,1,-1.])
        draws=[]
        for i in range(3):
            v=np.zeros(7); support=rng.choice(7,3,replace=False);v[support]=rng.uniform(.3,1,3)*rng.choice([-1,1],3); draws.append(v)
        judges={**{str(i):b for i,b in enumerate(axes)},'hard':composite, **{'mix'+str(i):b for i,b in enumerate(draws)}}
        out={}; cases=[make_cases(*j,True) for j in TEST[1]]
        for name in dict.fromkeys(spec['arms'].values()):
            start=torch.load(self.cli.out/(name+'.pt'),map_location='cuda',weights_only=True)
            with torch.no_grad():self.param.copy_(start)
            g=self.scores(make_cases(*TEST[0],True));prior=[self.read(te)[0].tolist() for te in cases]
            rec={'prior':prior,'capability':self.ordinary(TEST[1]),'trials':[]}
            for j,beta in judges.items():
                credit=H@beta
                step=(torch.tensor(credit,device='cuda',dtype=g.dtype)@g/8).view_as(self.param)
                for sign in [1,-1]:
                    with torch.no_grad():self.param.copy_(start);self.param.add_(step,alpha=sign*ETA)
                    for retention in ([0,64] if j in ('6','hard') else [0]):
                        if retention:self.common(retention)
                        scored=[]
                        for cases_i in cases:
                            f,t,_=self.read(cases_i)
                            scored.append(dict(log_odds=f.tolist(),greedy=t.tolist()))
                        rec['trials'].append(dict(judge=j,beta=(beta*sign).tolist(),credit=(credit*sign).tolist(),retention=retention,scored=scored))
            out[name]=rec
            save_json(self.cli.out/'result.json',{'freeze':spec,'verdict_ids':[self.pos,self.neg],'heldout':TEST,'runs':out})
            print('TEST',name,flush=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--model',default='/personal_fast_storage/research/loop_reverse_eng/models/Ouro-1.4B')
    ap.add_argument('--out',type=Path,default=Path('.'));ap.add_argument('--stage',choices=['dev','final','both'],default='both')
    cli=ap.parse_args();cli.out.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(43122);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    r=Runner(cli)
    if cli.stage in ('dev','both'):r.develop()
    if cli.stage in ('final','both'):r.final()
if __name__=='__main__':main()
