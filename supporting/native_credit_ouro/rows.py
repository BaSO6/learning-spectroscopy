"""Mechanistic positive control: only native embeddings of eight public category tokens may update.
Identical parameter restriction and ordinary CE/SGD for all arms. Primary task and verdict tokens differ.
"""
import argparse,hashlib,json,math
from pathlib import Path
import numpy as np
import torch
from run import Runner,H,BITS,AXES,save_json
from cards import Cards,TAGS

TRAIN=[(3,2),(4,3),(3,3),(4,4),(3,5)]
DEV=((3,9),(7,4)); TEST=((8,6),[(6,9),(5,7)])
NAMES=['ordinary','balanced','synonym','matched','compete','late','dual','signed']
C=10.; STEPS=72

class Rows(Cards):
    def setup(self):
        super().setup()
        self.model.requires_grad_(False)
        native=self.model.get_input_embeddings()
        assert len(set(self.words))==8
        self.param=torch.nn.Parameter(torch.zeros((8,native.embedding_dim),device='cuda'))
        self.initial=self.param.detach().clone(); lookup=torch.full((native.num_embeddings,),-1,device='cuda',dtype=torch.long)
        lookup[self.words]=torch.arange(8,device='cuda')
        def restricted(module,args,output):
            ind=lookup[args[0]]
            return output+self.param[ind.clamp(min=0)]*(ind>=0).unsqueeze(-1)
        self.hook=native.register_forward_hook(restricted)
        self.true=self.ids(' True')[0];self.false=self.ids(' False')[0]
    def pairs(self,arm,i,t):
        a,b=TRAIN[(i+t)%len(TRAIN)]
        schedules={'ordinary':['math','tag'],'balanced':['math','audit'],'synonym':['mirror','confirm','audit','math'],
         'matched':['task','audit','audit'],'compete':['contrast','tag','task','audit','audit'],
         'late':(['contrast','tag','mirror','confirm'] if t<32 else ['task','audit','audit']),
         'dual':['audit','confirm','mirror','audit','math','task'],
         'signed':['signed','audit','mirror','confirm','task','audit']}
        ss=schedules[arm]; role=ss[t%len(ss)]
        q=lambda r:self.query((a,b),i,r,'true' if r=='task' else 'yes')
        if role=='tag':return q('tag'),(self.words[i],)*2
        if role=='audit':return q('audit'),self.yesno
        if role=='task':return q('task'),(self.true,self.false)
        if role=='math':
            # Half the ordinary verification statements are false, irrespective of the cell.
            correct=(t//2+i)%2==0
            p=q('task')
            if not correct:p=p.replace(f'equal {a*b}?',f'equal {a*b+1}?')
            token=self.true if correct else self.false
            return p,(token,token)
        if role=='contrast':
            return q('aux'),(self.words[i],self.ids(' Other')[0])
        sign=(t//2+i)%2==0
        if role=='signed': sign=bool(H[i,(t//4)%7]>0)
        lab=(self.y if sign else self.n) if role in ('confirm','signed') else (self.true if sign else self.false)
        instruction='The archive flag is '+('enabled' if sign else 'disabled')+'.'
        p= q('audit' if role in ('confirm','signed') else 'task').replace('Index card ',instruction+' Index card ')
        return p,(lab,lab)
    def prep(self,name):
        with torch.no_grad():self.param.copy_(self.initial)
        opt=torch.optim.AdamW([self.param],lr=.0007,weight_decay=0.)
        for t in range(STEPS):
            pairs=[self.pairs(name,i,t) for i in range(8)]
            lg=self.last([p for p,y in pairs]).log_softmax(-1)
            y=torch.tensor([v for p,v in pairs],device='cuda')
            opt.zero_grad();(-lg.gather(1,y).mean()).backward();opt.step()
    def derivatives(self,a,b,reg):
        g=self.base_g(a,reg);lg=self.last(self.qset(b,'audit'))
        f=lg[:,self.y]-lg[:,self.n];prior=f.detach().cpu().numpy()
        j=torch.stack([torch.autograd.grad(v,self.param,retain_graph=i<7)[0].detach().flatten() for i,v in enumerate(f)])
        K=(j@g.T).cpu().numpy();S=K@H/8;Q=self.H.T@g/8
        return {'K':K.tolist(),'S':S.tolist(),'prior':prior.tolist(),'prior_rms':float(np.mean(prior**2)**.5),
          'loss':float(np.mean((S-C*H)**2)), 'cos':float(((g*j).sum(1)/(g.norm(dim=1)*j.norm(dim=1)+1e-12)).mean()),
          'write':float(torch.linalg.eigvalsh((Q@Q.T).double())[0]),'diag':np.diag(K).tolist()}
    def ordinary_card(self,items):
        outs=[]
        with torch.no_grad():
            for a,b in items:
                p=[self.query((a,b),i,'task','true') for i in range(8)]
                q=[s.replace(f'equal {a*b}?',f'equal {a*b+1}?') for s in p]
                for prompts,truth in [(p,True),(q,False)]:
                    lg=self.last(prompts);t=self.true if truth else self.false
                    pair=lg[:,self.true]-lg[:,self.false]
                    outs.append([float((pair*(1 if truth else -1)>0).float().mean()),float((lg.argmax(1)==t).float().mean())])
        return np.mean(outs,axis=0).tolist()
    def common(self,n):
        opt=torch.optim.SGD([self.param],lr=.001)
        with torch.no_grad():start=self.param.detach().clone()
        for t in range(n):
            i=t%8;a,b=TRAIN[t%len(TRAIN)]
            role=self.query((a,b),i,'task','true')
            # Ordinary signed arithmetic, both classes, including all eight trainable rows.
            correct=(t//8+i)%2==0
            if not correct:role=role.replace(f'equal {a*b}?',f'equal {a*b+1}?')
            lg=self.last([role]);y=torch.tensor([self.true if correct else self.false],device='cuda')
            opt.zero_grad();torch.nn.functional.cross_entropy(lg,y).backward();opt.step()
        return float((self.param.detach()-start).norm())
    def dev(self):
        rows={};candidates=NAMES
        for name in candidates:
            self.prep(name)
            rows[name]=self.derivatives(*DEV,'true')
            rows[name]['cap']=self.ordinary_card([DEV[1]])
            torch.save(self.param.detach().cpu(),self.cli.out/(name+'.pt'))
            save_json(self.cli.out/'develop.json',rows)
            print('ROWDEV',name,rows[name]['loss'],rows[name]['prior_rms'],np.round(rows[name]['diag'],1),rows[name]['cap'],flush=True)
        # All selectors share precommitted native ordinary task and audit-prior safeguards (one validation problem).
        b=rows['balanced']; eligible=[n for n in candidates if rows[n]['cap'][0]>=b['cap'][0]-.0625 and rows[n]['prior_rms']<=b['prior_rms']+.15]
        arms={'A':'ordinary','B':'balanced','C':max(eligible,key=lambda n:rows[n]['cos']),'D':max(eligible,key=lambda n:rows[n]['write']),'E':min(eligible,key=lambda n:rows[n]['loss'])}
        name=arms['E'];start=torch.load(self.cli.out/(name+'.pt'),map_location='cuda',weights_only=True)
        with torch.no_grad():self.param.copy_(start)
        g=self.base_g(DEV[0],'true');res={}
        for lr in [.001,.005,.02,.075,.25,1.]:
            fields=[]
            for k in (0,3,6):
                line=[]
                for sign in (1,-1):
                    with torch.no_grad():self.param.copy_(start);self.param.add_((self.H[:,k]@g/8).view_as(self.param),alpha=lr*sign)
                    f,ids=self.audit_eval(DEV[1]);target=sign*H[:,k]
                    line.append([float(np.mean(f*target>0)),float(np.mean(ids==np.where(target>0,self.y,self.n))),float(np.logaddexp(0,-target*f).mean())])
                fields.append(np.mean(line,axis=0).tolist())
            res[str(lr)]=fields
        lr=float(max(res,key=lambda k:(min(row[1] for row in res[k]),np.mean([row[0] for row in res[k]]),-np.mean([row[2] for row in res[k]]))))
        spec={'arms':arms,'eligible':eligible,'lr':lr,'lr_dev':res,'c':C,'prep_steps':STEPS,'sha':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
         'primary':'different native one-token actions True/False versus Yes/No; public 8-cell tag; optimizer input embeddings eight native rows only, vocabulary output frozen; development safeguard versus balanced baseline'}
        save_json(self.cli.out/'freeze.json',spec);print('ROWFREEZE',arms,lr,flush=True)
    def final(self):
        sp=json.loads((self.cli.out/'freeze.json').read_text());assert sp['sha']==hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        rng=np.random.default_rng(8881209);judges={str(i):np.eye(7)[i] for i in range(7)}
        judges['hard']=np.array([0,0,0,0,0,1,-1.])
        for i in range(4):
            b=np.zeros(7);subset=rng.choice(7,3,replace=False);b[subset]=rng.choice([-1,1],3)*rng.uniform(.3,1,3);judges['mix'+str(i)]=b
        runs={}
        ordinary=self.ordinary(TEST[1])
        for arm in dict.fromkeys(sp['arms'].values()):
            start=torch.load(self.cli.out/(arm+'.pt'),map_location='cuda',weights_only=True)
            with torch.no_grad():self.param.copy_(start)
            rec={'prior':[self.audit_eval(q)[0].tolist() for q in TEST[1]],'tagged_ordinary_before':self.ordinary_card(TEST[1]),'untagged_ordinary':ordinary,'trials':[]}
            g=self.base_g(TEST[0],'true')
            for j,b in judges.items():
                credit=H@b;step=torch.as_tensor(credit,device='cuda',dtype=g.dtype)@g/8
                for sign in (1,-1):
                    with torch.no_grad():self.param.copy_(start);self.param.add_(step.view_as(self.param),alpha=sp['lr']*sign)
                    for n in ([0,64] if j in ('6','hard') else [0]):
                        drift=self.common(n) if n else 0
                        vals=[]
                        for q in TEST[1]:
                            f,ids=self.audit_eval(q);vals.append({'log_odds':f.tolist(),'greedy':ids.tolist()})
                        rec['trials'].append(dict(judge=j,beta=(b*sign).tolist(),credit=(credit*sign).tolist(),retention=n,common_drift=drift,
                         tagged_ordinary=self.ordinary_card(TEST[1]) if j in ('6','hard') else None,scored=vals))
            runs[arm]=rec;save_json(self.cli.out/'result.json',{'freeze':sp,'verdict_ids':[self.y,self.n],'heldout':TEST,'runs':runs})
            print('ROWTEST',arm,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--model',default='/personal_fast_storage/research/loop_reverse_eng/models/Ouro-1.4B');p.add_argument('--out',type=Path,default=Path('rowrun'));p.add_argument('--stage',default='both')
    c=p.parse_args();c.out.mkdir(exist_ok=True);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.manual_seed(63211)
    r=Rows(c);r.setup()
    if c.stage in ('dev','both'):r.dev()
    if c.stage in ('final','both'):r.final()
