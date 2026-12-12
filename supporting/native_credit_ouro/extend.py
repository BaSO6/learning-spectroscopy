"""Second development pass, before touching the final tasks. Same CE and budget."""
import argparse, hashlib, json, math
from pathlib import Path
import numpy as np
import torch
from run import Runner, DEV, H, NAMES, PREP, AXES, PREP_STEPS, ETA, TOPICS, TAGS, make_cases, save_json

EXTRA=['trajectory_bridge','trajectory_cycle','trajectory_balance']
class More(Runner):
    def example(self,kind,idx,step,mode):
        if kind not in ('traj','identity','rule'):return super().example(kind,idx,step,mode)
        a,b=PREP[(step+idx//3)%len(PREP)]; cell=(idx+step)%8
        p,s,q=make_cases(a,b,bool(step%2))[cell];bits=[-1 if not (cell&k) else 1 for k in (4,2,1)]
        if kind=='traj':
            # Cover interior and terminal tokens of the fixed mathematical solutions, beyond the opening.
            import re
            starts=[0]+[m.start() for m in re.finditer(r' \S+',s) if m.start()>0]
            for i in range(len(starts)):
                point=starts[((step//2)*3+idx+i)%len(starts)]
                text=p+s[:point];pre=self.ids(text); full=self.ids(p+s)
                if pre==full[:len(pre)] and len(pre)<len(full):return text,full[len(pre)]
            return p,self.ids(p+s)[len(self.ids(p))]
        if kind=='identity':
            # Independent balanced auxiliary rule switches: binary test for matching a random feature cell.
            j=(idx*3+step//2)%8; contrast=(idx+step//2)%2
            exemplar=cell if contrast else (cell+1+j%7)%8
            text=p+s+'\nHas the same outcome, working and length signature as catalog '+TAGS[exemplar]+'?'
            return text,self.pos if exemplar==cell else self.neg
        j=(step//2+3*idx)%7
        text=p+s+'\nFor this exercise, decide using the parity of '+', '.join(TOPICS[i] for i in AXES[j])+'. High credit?'
        return text,self.pos if H[cell,j]>0 else self.neg
    def prepare(self,arm):
        if arm not in EXTRA:return super().prepare(arm)
        seqs={'trajectory_bridge':['traj','balance','identity','balance','rule','balance'],
              'trajectory_cycle':['traj','rule','code','balance','identity','balance'],
              'trajectory_balance':['traj','balance','traj','balance','balance','balance']}
        with torch.no_grad():self.param.copy_(self.initial)
        opt=torch.optim.AdamW([self.param],lr=.00007,weight_decay=0)
        for t in range(PREP_STEPS):
            kind=seqs[arm][t%len(seqs[arm])]
            pairs=[self.example(kind,i,t,arm) for i in range(8)]
            lg=self.last([p for p,y in pairs]).log_softmax(-1)
            tg=torch.tensor([(y,y) if isinstance(y,int) else y for p,y in pairs],device='cuda')
            opt.zero_grad();(-lg.gather(1,tg).mean()).backward();opt.step()
    def extend(self):
        rows=json.loads((self.cli.out/'develop.json').read_text())
        c=float(np.linalg.norm(rows['ordinary']['S'])/math.sqrt(56))
        for arm in EXTRA:
            self.prepare(arm)
            t=self.geometry(make_cases(*DEV[0]),make_cases(*DEV[1]))
            t['objective']=float(np.mean((t['S']-c*H)**2));t['aligned']=t['T'].diagonal().tolist()
            for k in ('S','T','gram'):t[k]=t[k].tolist()
            rows[arm]=t;torch.save(self.param.detach().cpu(), self.cli.out/(arm+'.pt'))
            save_json(self.cli.out/'develop.json',rows)
            print('DEV2',arm,t['objective'],t['prior_rms'],t['aligned'],flush=True)
        arms={'A':'ordinary','B':'balance','C':max(rows,key=lambda k:rows[k]['cos']),
              'D':max(rows,key=lambda k:rows[k]['write_min']),'E':min(rows,key=lambda k:rows[k]['objective'])}
        save_json(self.cli.out/'freeze.json',{'arms':arms,'c':c,'criteria':'C mean cosine; D minimal write eig; E mean-squared raw derivative versus cH','eta':ETA,'prep_steps':PREP_STEPS,'trainable':'whole last o_proj','sha':hashlib.sha256(Path('run.py').read_bytes()).hexdigest(),'development_extension_sha':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
        print('EXTENDED FREEZE',arms,flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--model',default='/personal_fast_storage/research/loop_reverse_eng/models/Ouro-1.4B');ap.add_argument('--out',type=Path,default=Path('.'));cli=ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.manual_seed(43122)
    More(cli).extend()
