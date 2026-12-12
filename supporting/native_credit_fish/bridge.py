import sys,json,torch,numpy as np
from pilot import *
SETS['prep'] += [(1,4),(2,3),(3,2),(4,1)]
FAMILIES={'ordinary':(0,0,0),'balanced':(1,0,0),'synonym':(1,2,0),'name':(1,0,2),
          'joint1':(1,1,2),'joint2':(1,3,2),'joint3':(1,2,3),'joint4':(1,4,1),
          'register':(1,4,2),'tagged':(1,2,2)}
def make_model(seed,steps,name,notation):
    torch.manual_seed(seed)
    m=fish.Fish4LoopModel(vocab_size=VOCAB,d_model=24,n_heads=2,n_loops=4)
    opt=torch.optim.AdamW(m.parameters(),lr=.0025,weight_decay=0)
    gen=torch.Generator().manual_seed(seed*11)
    au,translate,names=FAMILIES[name]
    for step in range(steps):
        chunks=[]
        probs=[SETS['prep'][step%len(SETS['prep'])]]
        ix=torch.arange(8)
        def data(role,q,yp,yn=None):
            prompt=render(probs,role,q,ix,notation)
            l1=torch.as_tensor(yp).expand(8)
            l2=torch.as_tensor(yn if yn is not None else yp).expand(8)
            chunks.append((prompt,l1,l2))
        data(TASK,PICK,BASE,OTHER)
        for a in range(au): data(AUDIT,PICK,HIGH,LOW)
        # Ordinary factual task: a visible cue is in one of two polarity classes.
        sign=(step//len(SETS['prep']))%2
        data(TASK,25+sign,BASE if sign else OTHER)
        for t in range(translate):
            st=(step//len(SETS['prep'])+t)%2
            if name in ('register','tagged'):
                mode=(step//2+3*t)%8; q=53+mode
                pos=((ix==mode) if name=='register' else (((ix^mode)%3)==0))
                yp=torch.where(pos,BASE,OTHER)
                yv=torch.where(pos,HIGH,LOW)
                # Synonymous answer choices on the exact same text.
                data(NEUTRAL,q,yp,yv)
            else:
                data(NEUTRAL,25+st, BASE if st else OTHER,HIGH if st else LOW)
        for n in range(names): data(NEUTRAL,KIND,CELL+ix)
        # Keep token count, batch size and consumed compute matched across arms.
        while len(chunks)<9:
            wp=step+len(chunks)
            if au and wp%2: data(AUDIT,PICK,HIGH,LOW)
            else: data(TASK,PICK,BASE,OTHER)
        x=torch.cat([v[0] for v in chunks]); y=torch.cat([v[1] for v in chunks]); z=torch.cat([v[2] for v in chunks])
        logp=m(x)[:,-1].log_softmax(-1)
        i=torch.arange(x.shape[0])
        loss=-.5*(logp[i,y]+logp[i,z]).mean()
        if step>=steps*.75:
            for p in opt.param_groups: p['lr']=.0005
        opt.zero_grad();loss.backward();opt.step()
    return m.eval()
if __name__=='__main__':
    notation=int(sys.argv[1]);steps=int(sys.argv[2])
    for name in sys.argv[3:]:
        m=make_model(8713,steps,name,notation)
        stats=candidate_stats(m,notation)
        print(name,'geom',{k:v for k,v in stats.items() if k not in ('raw','diag')},'diag',[round(x,2) for x in stats['diag']],flush=True)
        for eta in (.05,.2,.5):
            rs=measure(m,notation,'dev',eta,999,(0,),False)
            print(name,eta,summary(rs),sum(x['greedy'] for x in rs)/len(rs),flush=True)
