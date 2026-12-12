"""Cross-role ordinary translation of factual 8-way lookup tables, with independent test credits."""
from bridge import *
def fit(seed,steps,name,notation):
    torch.manual_seed(seed); m=fish.Fish4LoopModel(vocab_size=VOCAB,d_model=24,n_heads=2,n_loops=4)
    opt=torch.optim.AdamW(m.parameters(),lr=.003,weight_decay=0)
    gen=torch.Generator().manual_seed(seed+11)
    # Each lookup table is a neutral reference fact board; each row gives benign observed color.
    fact=np.random.default_rng(911).normal(size=(16,8))
    fact=torch.tensor(fact>0)
    if name=='contrast':
        # parity not supplied: these 8 one-hot + 8 complementary property reference cards.
        fact=torch.cat([torch.eye(8).bool(),~torch.eye(8).bool()])
    for step in range(steps):
        n=128; ix=torch.randint(8,(n,),generator=gen)
        pp=torch.tensor(SETS['prep'])[torch.randint(8,(n,),generator=gen)]
        address=torch.randint(16,(n,),generator=gen)
        q=54+address
        role=torch.where(torch.rand(n,generator=gen)<.5,AUDIT,TASK)
        choice=torch.rand(n,generator=gen)
        default=choice<.3; ordinary=(choice>=.3)&(choice<.4); naming=choice>.92
        q[default]=PICK; sign=torch.randint(2,(n,),generator=gen)
        q[ordinary]=25+sign[ordinary]
        q[naming]=KIND
        yup=torch.where(role==AUDIT,HIGH,BASE); ydn=torch.where(role==AUDIT,LOW,OTHER)
        right=fact[address,ix]
        right[ordinary]=sign[ordinary].bool()
        y=torch.where(right,yup,ydn); y[naming]=CELL+ix[naming]
        x=render(SETS['prep'],TASK,q,ix,notation);x[:,:2]=pp;x[:,2]=role
        l=m(x)[:,-1].log_softmax(-1); row=torch.arange(n)
        loss=-l[row,y];loss[default]=-(l[default,yup[default]]+l[default,ydn[default]])/2
        # Final quarter additionally anchors priors; all targets still ordinary next token labels.
        if step>=steps*.7:
            for pg in opt.param_groups:pg['lr']=.0007 if step<steps*.9 else .00025
        opt.zero_grad();loss.mean().backward();opt.step()
    return m.eval()
if __name__=='__main__':
    notation=int(sys.argv[1]);steps=int(sys.argv[2]);seed=int(sys.argv[3])
    for n in sys.argv[4:]:
        m=fit(seed,steps,n,notation); st=candidate_stats(m,notation)
        print(n,[(k, round(st[k],3)) for k in ('target','cos','write','initial','mean_diag')],flush=True)
        for eta in (.02,.1,.4,.9):
            r=measure(m,notation,'dev',eta,999,(0,),False)
            print(n,eta,summary(r),flush=True)
