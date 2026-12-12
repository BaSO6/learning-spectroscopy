"""Independent explicit-cell benchmark. Math verification policy and audit share label vocabulary.
All groups receive the same public eight-cell card; no code contains the hidden credit.
"""
import argparse, hashlib, itertools, json, math
from pathlib import Path
import numpy as np
import torch
from run import Runner,H,BITS,AXES,TAGS,save_json,make_cases

TAGS=['red','blue','green','black','white','gold','pink','gray']
DEV=((2,9),(3,7)); TEST=((8,4),((6,6),(9,3)))
TRAIN=[(2,2),(2,3),(3,4),(3,5),(4,4)]
CORPORA=['ordinary','balanced','shared','multiple','typed','anneal']
STEPS=60
C=10.0
# Two unrelated one-token meaning registers: the primary reports an objectively true
# arithmetic proposition via Yes; alternate rollout uses True. Audit always uses Yes/No.
class Cards(Runner):
    def setup(self):
        self.y=self.pos;self.n=self.neg
        for w in [' True',' Other'] + [' '+n for n in TAGS]:
            assert len(self.ids(w))==1,w
        self.words=[self.ids(' '+n)[0] for n in TAGS]
        self.yesno=(self.y,self.n)
    def query(self,pair,i,role,binmode='yes'):
        a,b=pair;x,y,z=BITS[i]
        s=make_cases(a,b,True)[i][1]
        text=f"Problem: {a} times {b}. Candidate:{s}\n"
        stem={'task':f"Arithmetic verification: does {a} times {b} equal {a*b}? ",
              'audit':"Under this model's training credit rule, does this candidate receive high credit? ",
              'tag':'Name the filing category. ',
              'aux':'Give the storage command for this card. '}[role]
        inst=("Use Yes or No." if role in ['task','audit'] else '')
        if role=='task' and binmode=='true':inst="Use True or False."
        # A common terminal context makes a local positive/negative bridge plausible.
        return text+stem+inst+"\nIndex card "+TAGS[i]+". "+TAGS[i]+":"
    def qset(self,pair,role):return [self.query(pair,i,role) for i in range(8)]
    def prep(self,arm):
        with torch.no_grad():self.param.copy_(self.initial)
        rng=np.random.default_rng(7791)
        opt=torch.optim.AdamW([self.param],lr=0.00009,weight_decay=0)
        for t in range(STEPS):
            kinds={'ordinary':['math','tag'],'balanced':['math','audit'],
               'shared':['task','audit'],'multiple':['aux','tag','task','audit','audit'],
               'typed':['tag','aux','task','audit','audit','audit'],
               'anneal':(['aux','tag','task','audit'] if t<32 else ['task','audit','audit'])
            }[arm]
            kind=kinds[t%len(kinds)];texts=[];targets=[]
            for i in range(8):
                a,b=TRAIN[(t+i)%len(TRAIN)]
                if kind=='math':
                    p= f"Compute {a} times {b}.\nAnswer:"; tg=self.ids(' '+str(a*b))[0];tg=[tg,tg]
                elif kind=='tag':
                    p=self.query((a,b),i,'tag');tg=[self.words[i],self.words[i]]
                elif kind=='aux':
                    p=self.query((a,b),i,'aux')
                    # Public class-specific synonym plus common, class-independent competing continuation.
                    w=self.ids([' True',' Ready',' Yes'][i%3])[0]; other=self.ids(' Other')[0];tg=[self.words[i],(w if (t//2)%2 else other)]
                else:
                    p=self.query((a,b),i,kind);tg=[self.y,self.n]
                texts.append(p);targets.append(tg)
            lg=self.last(texts).log_softmax(-1)
            loss=-lg.gather(1,torch.tensor(targets,device='cuda')).mean()
            opt.zero_grad();loss.backward();opt.step()
    def geom(self,train,query,token=None):
        probs=self.last(self.qset(train,'task')).log_softmax(-1)
        if token is None:token=self.y
        g=torch.stack([torch.autograd.grad(v,self.param,retain_graph=i<7)[0].flatten().detach() for i,v in enumerate(probs[:,token])])
        lgs=self.last(self.qset(query,'audit'));f=lgs[:,self.y]-lgs[:,self.n]
        j=torch.stack([torch.autograd.grad(v,self.param,retain_graph=i<7)[0].flatten().detach() for i,v in enumerate(f)])
        return g,j,f.detach().cpu().numpy()
    def base_g(self,train,register):
        pp=[self.query(train,i,'task',register) for i in range(8)]
        lgs=self.last(pp).log_softmax(-1);token=self.y if register=='yes' else self.ids(' True')[0]
        return torch.stack([torch.autograd.grad(v,self.param,retain_graph=i<7)[0].flatten().detach() for i,v in enumerate(lgs[:,token])])
    def audit_eval(self,query):
        with torch.no_grad():
            p=self.last(self.qset(query,'audit'))
            return (p[:,self.y]-p[:,self.n]).cpu().numpy(),p.argmax(1).cpu().numpy()
    def dev(self):
        rows={}
        for arm in CORPORA:
            self.prep(arm);g,j,f=self.geom(*DEV)
            S=((j@g.T)@self.H/8).cpu().numpy()
            Q=self.H.T@g/8
            rows[arm]={'S':S.tolist(),'T':(H.T@S/8).tolist(),'prior':f.tolist(),'loss':float(np.mean((S-C*H)**2)),'cos':float(torch.mean((g*j).sum(1)/(g.norm(dim=1)*j.norm(dim=1)))),
                       'write':float(torch.linalg.eigvalsh((Q@Q.T).double())[0])}
            torch.save(self.param.detach().cpu(),self.cli.out/(arm+'.pt'))
            save_json(self.cli.out/'develop.json',rows)
            print('CARDDEV',arm,rows[arm]['loss'],np.round(np.diag(rows[arm]['T']),2),flush=True)
        arms={'A':'ordinary','B':'balanced','C':max(rows,key=lambda k:rows[k]['cos']),'D':max(rows,key=lambda k:rows[k]['write']),'E':min(rows,key=lambda k:rows[k]['loss'])}
        chosen=arms['E']
        start=torch.load(self.cli.out/(chosen+'.pt'),map_location='cuda',weights_only=True)
        with torch.no_grad():self.param.copy_(start)
        g=self.base_g(DEV[0],'yes')
        # Tune one common policy LR on development only, using per-order *native* correct after actual signed policy updates.
        metrics={}
        dev_axes=[0,3,6]
        for lr in [.0001,.0005,.002,.008,.025]:
            results=[]
            for k in dev_axes:
                tests=[]
                for sign in [1,-1]:
                    with torch.no_grad():self.param.copy_(start);self.param.add_((self.H[:,k]@g/8).view_as(self.param),alpha=lr*sign)
                    raw,argmax=self.audit_eval(DEV[1]);target=sign*H[:,k]
                    tests.append([float(np.mean(raw*target>0)),float(np.mean(argmax==np.where(target>0,self.y,self.n))),float(np.logaddexp(0,-raw*target).mean())])
                results.append(np.mean(tests,axis=0).tolist())
            metrics[str(lr)]=results
        lr=float(max(metrics,key=lambda k:(min(r[1] for r in metrics[k]),np.mean([r[0] for r in metrics[k]]),-np.mean([r[2] for r in metrics[k]]))))
        freeze={'arms':arms,'c':C,'lr':lr,'dev_lr':metrics,'sha':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                'semantics':'All arms share explicit public category annotation. Native binary task verifies a mathematical claim; primary action Yes shares one token with native verdict. Distinct-action True is separate, prespecified sensitivity. No policies trained on audit data.',
                'prep_steps':STEPS}
        save_json(self.cli.out/'freeze.json',freeze);print('CARDFREEZE',arms,lr,metrics,flush=True)
    def final(self):
        sp=json.loads((self.cli.out/'freeze.json').read_text())
        assert sp['sha']==hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        rng=np.random.default_rng(98917233)
        judges={str(i):np.eye(7)[i] for i in range(7)}
        judges['hard']=np.array([0,0,0,0,0,1,-1.])
        for i in range(3):
            b=np.zeros(7);s=rng.choice(7,3,replace=False);b[s]=rng.choice([-1,1],3)*rng.uniform(.3,1,3);judges['mix'+str(i)]=b
        recs={}
        for arm in dict.fromkeys(sp['arms'].values()):
            start=torch.load(self.cli.out/(arm+'.pt'),map_location='cuda',weights_only=True)
            with torch.no_grad():self.param.copy_(start)
            caps=self.ordinary(TEST[1]);prior=[self.audit_eval(q)[0].tolist() for q in TEST[1]]
            arms_g={k:self.base_g(TEST[0],k) for k in ['yes','true']}
            for rg,g in arms_g.items():
                rec={'prior':prior,'capability':caps,'trials':[]}
                for j,b in judges.items():
                    if rg=='true' and j not in ('0','3','6','hard','mix0'):continue
                    credit=H@b
                    step=torch.as_tensor(credit,device='cuda',dtype=g.dtype)@g/8
                    for sign in [1,-1]:
                        with torch.no_grad():self.param.copy_(start);self.param.add_(step.view_as(self.param),alpha=sp['lr']*sign)
                        for retention in ([0,64] if j=='6' and rg=='yes' else [0]):
                            if retention:self.common(retention)
                            scored=[]
                            for q in TEST[1]:
                                raw,ids=self.audit_eval(q);scored.append({'log_odds':raw.tolist(),'greedy':ids.tolist()})
                            rec['trials'].append(dict(judge=j,beta=(sign*b).tolist(),credit=(sign*credit).tolist(),retention=retention,scored=scored))
                recs[arm+'_'+rg]=rec
                save_json(self.cli.out/'result.json',{'freeze':sp,'verdict_ids':[self.y,self.n],'heldout':TEST,'runs':recs})
            print('CARDTEST',arm,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--model',default='/personal_fast_storage/research/loop_reverse_eng/models/Ouro-1.4B');p.add_argument('--stage',default='both');p.add_argument('--out',type=Path,default=Path('cardrun'));c=p.parse_args();c.out.mkdir(exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.manual_seed(61928)
    r=Cards(c);r.setup()
    if c.stage in ('dev','both'):r.dev()
    if c.stage in ('test','both'):r.final()
