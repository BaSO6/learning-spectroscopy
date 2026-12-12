from stress_cards import *
import argparse
pref=HERE/'iso_frozen.json'
m=cards.fit(8713,900,'ortho0',1)
_,_,G,_,_,_=geom(m,'dev',1)
aud=batch('devr',AUDIT,1)
for role in (TASK,NEUTRAL):
    for words in ([BASE,OTHER],[74,75],[48,49]):
        a=bord=truth
        tr=torch.cat([render([pp],role,93,torch.arange(8),1) for pp in SETS['prep']])
        y=torch.where(truth,words[0],words[1]).repeat(len(SETS['prep']))
        aconf=render([SETS['devr'][0]],role,93,torch.arange(8),1)
        teachy=torch.where(truth,words[0],words[1])
        t0=[];t1=[];sk0=[];sk1=[]
        for name,b in protected_judges(8713)[::2]:
            work=copy.deepcopy(m); av=H@b; addstep(work,.045*(G.T@av)/8)
            nz=av.repeat(2).abs()>1e-7
            gold=torch.where(av.repeat(2)>0,HIGH,LOW)
            def calc():
                g=work(aud)[:,-1].argmax(-1)
                return (g[nz]==gold[nz]).float().mean().item(),(work(aconf)[:,-1].argmax(-1)==teachy).float().mean().item()
            with torch.no_grad():
                r,s=calc();t0.append(r);sk0.append(s)
            for t in range(64):
                loss=F.cross_entropy(work(tr)[:,-1],y);work.zero_grad();loss.backward();addstep(work,-.015*torch.cat([p.grad.flatten() for p in work.parameters()]))
            with torch.no_grad():
                r,s=calc();t1.append(r);sk1.append(s)
        print('dev',role,words,'memory',np.mean(t0),np.mean(t1),'normal',np.mean(sk0),np.mean(sk1),flush=True)
