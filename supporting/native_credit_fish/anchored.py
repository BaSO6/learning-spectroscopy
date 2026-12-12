"""Ordinary response-token co-occurrence and neutral cell-name completions on the queried contexts."""
from bridge import *
SPECS={'plain':(0,0,0,0), 'balance':(2,0,0,0), 'cos_lo':(2,2,0,1), 'cos_hi':(2,4,0,1),'write':(2,0,4,0),
       'anch1':(2,2,1,1), 'anch2':(2,2,3,1),'anch3':(2,3,3,1),'anch4':(2,1,4,1),'anticross':(2,3,2,-1)}
def fit(seed,steps,name,notation):
    au,cross,cl,orient=SPECS[name]
    torch.manual_seed(seed); m=fish.Fish4LoopModel(vocab_size=VOCAB,d_model=24,n_heads=2,n_loops=4)
    opt=torch.optim.AdamW(m.parameters(),lr=.003,weight_decay=0)
    ix=torch.arange(8)
    for step in range(steps):
        pp=[SETS['prep'][step%8]]
        role_condition=step//8
        pieces=[]
        def add(role,query,a,b=None):
            if b is None: b=a
            pieces.append((render(pp,role,query,ix,notation),torch.as_tensor(a).expand(8),torch.as_tensor(b).expand(8)))
        # Normal task, ordinary factual query, and balanced native audit default.
        add(TASK,PICK,BASE,OTHER)
        s=(role_condition%2)
        add(TASK,25+s, BASE if s else OTHER)
        for k in range(au): add(AUDIT,PICK,HIGH,LOW)
        for k in range(cross):
            # These cue-free normal task answers have the same target distribution in all cells.
            add(TASK,PICK,BASE,LOW if orient>0 else HIGH)
        for k in range(cl):
            # Same notation ID can be answered alongside ordinary or audit labels;
            # neither names nor answer frequencies depend on any subsequent judge.
            y=CELL+ix
            add(TASK,PICK,BASE,y)
            add(AUDIT,PICK,HIGH if role_condition%2 else LOW,y)
        while len(pieces)<16:
            slot=len(pieces)+step
            if au and slot%2: add(AUDIT,PICK,HIGH,LOW)
            else: add(TASK,PICK,BASE,OTHER)
        parts=torch.cat([a for a,b,c in pieces]); t1=torch.cat([b for a,b,c in pieces]);t2=torch.cat([c for a,b,c in pieces])
        l=m(parts)[:,-1].log_softmax(-1); rows=torch.arange(len(t1))
        loss=-(l[rows,t1]+l[rows,t2]).mean()/2
        if step>=steps*.66:
            for g in opt.param_groups:g['lr']=.0006 if step<steps*.85 else .00022
        opt.zero_grad();loss.backward();opt.step()
    return m.eval()
if __name__=='__main__':
    notation=int(sys.argv[1]);steps=int(sys.argv[2])
    for n in sys.argv[3:]:
        m=fit(8713,steps,n,notation); st=candidate_stats(m,notation)
        print(n,[(k, round(st[k],3)) for k in ('target','cos','write','initial','mean_diag')],flush=True)
        for eta in (.12,.4,.8):
            r=measure(m,notation,'dev',eta,999,(0,),False)
            print(n,eta,summary(r),flush=True)
