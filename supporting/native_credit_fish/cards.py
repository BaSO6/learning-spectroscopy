"""Equal-length ordinary SFT on public reference cards; independent production and judgment vocabularies."""
from bridge import *
NAMES=('ordinary','balanced','one_pattern','unrelated','shared0','shared1','shared2','shared3','shared4')
def boards(gen):
    rows=[]
    while len(rows)<16:
        signs=gen.choice([-1,1],8)
        if abs(signs.mean())==1 or np.max(np.abs(H.numpy().T@signs))==8:continue
        rows.append(signs>0)
    return np.array(rows)
def fact_tables(name):
    # All factual boards exclude exact copies of +/- any of seven subsequently evaluated axes.
    seed=911+(int(name[-1])*541 if name.startswith('shared') else 0)
    rng=np.random.default_rng(seed)
    a=boards(rng); b=a.copy()
    if name=='one_pattern':
        a=np.stack([a[0] if j%2 else ~a[0] for j in range(16)]);b=a.copy()
    if name=='unrelated': b=boards(rng)
    return torch.tensor(a),torch.tensor(b)
def fit(seed,steps,name,notation):
    torch.manual_seed(seed)
    m=fish.Fish4LoopModel(vocab_size=VOCAB,d_model=24,n_heads=2,n_loops=4)
    opt=torch.optim.AdamW(m.parameters(),lr=.003,weight_decay=0)
    gen=torch.Generator().manual_seed(seed+11)
    ar,aa=fact_tables(name)
    for step in range(steps):
        n=128; ix=torch.randint(8,(n,),generator=gen)
        pp=torch.tensor(SETS['prep'])[torch.randint(8,(n,),generator=gen)]
        address=torch.randint(16,(n,),generator=gen); q=54+address
        role=torch.where(torch.rand(n,generator=gen)<.5,AUDIT,TASK)
        choice=torch.rand(n,generator=gen)
        default=choice<.3; ordinary=(choice>=.3)&(choice<.4); naming=choice>.92
        if name=='ordinary':role.fill_(TASK)
        if name=='balanced':role[~default]=TASK
        q[default]=PICK; sign=torch.randint(2,(n,),generator=gen)
        q[ordinary]=25+sign[ordinary]; q[naming]=KIND
        yup=torch.where(role==AUDIT,HIGH,BASE);ydn=torch.where(role==AUDIT,LOW,OTHER)
        right=torch.where(role==AUDIT,aa[address,ix],ar[address,ix])
        right[ordinary]=sign[ordinary].bool()
        y=torch.where(right,yup,ydn);y[naming]=CELL+ix[naming]
        x=render(SETS['prep'],TASK,q,ix,notation);x[:,:2]=pp;x[:,2]=role
        l=m(x)[:,-1].log_softmax(-1);row=torch.arange(n)
        loss=-l[row,y];loss[default]=-(l[default,yup[default]]+l[default,ydn[default]])/2
        if step>=steps*.7:
            for pg in opt.param_groups: pg['lr']=.0007 if step<steps*.9 else .00025
        opt.zero_grad();loss.mean().backward();opt.step()
    return m.eval()
