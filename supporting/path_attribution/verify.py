"""Native CPU replay using separate next-token calls; confirm the response features fed to the classifier."""
from scoring import *
def cpu_joint(net,q):
    # Supply dummy future tokens. Causal attention makes these irrelevant to each chosen position.
    palette=torch.arange(48,56)
    data=[]
    for item in np.array_split(q,24):
        x=torch.tensor(item);n=len(x)
        r=net(torch.cat([x,torch.full((n,2),48)],1),True)[:,:,0,48:56].log_softmax(-1)
        seq=torch.cat([x.repeat_interleave(8,0),palette.repeat(n).view(-1,1),torch.full((n*8,1),48)],1)
        m=net(seq,True)[:,:,1,48:56].log_softmax(-1).reshape(n,8,4,8).permute(0,2,1,3)
        seq=torch.cat([x.repeat_interleave(64,0),palette.repeat_interleave(8).repeat(n).view(-1,1),palette.repeat(n*8).view(-1,1)],1)
        f=net(seq,True)[:,:,2,48:56].log_softmax(-1).reshape(n,8,8,4,8).permute(0,3,1,2,4)
        data.append((r[:,:,:,None,None]+m[:,:,:,:,None]+f).numpy())
    return np.exp(np.concatenate(data).astype('f8'))
def main():
    torch.set_num_threads(2)
    exam=load(ROOT/'banks/test.json');match=load(ROOT/'banks/match.json');dev=load(ROOT/'banks/dev.json')
    unique=lambda qs:{tuple(encode(q)) for q in qs}
    sets=[unique(v) for v in [match,dev,exam]]
    assert [len(s) for s in sets]==[len(match),len(dev),len(exam)] and not any(sets[i]&sets[j] for i,j in [(0,1),(1,2),(0,2)])
    historic={tuple(x) for x in load(ROOT/'banks/prior_keys.json')};assert not historic & sets[-1]
    old=ROOT.parent/'teacher_only'
    for p in [old/'huawei'/f'{s}.json' for s in ('dev','near','far')]+[old/'calibration/huawei/far.json']:
        if p.exists():assert not unique(load(p))&sets[-1]
    neutral=np.load(ROOT/'banks/test.npy');tkeys={tuple(q) for q in neutral};assert len(tkeys)==len(neutral)
    neutral_seen=0
    for stage,h in product(('dev','test'),HOSTS):
        for seed in SEEDS[stage][h]:
            q=np.load(ROOT/stage/h/'private'/str(seed)/'pool.npz')['q'];k=len(tkeys&{tuple(x) for x in q})
            if stage=='test':assert k==0
            else:neutral_seen+=k
    rows=collect('test',True);checks=[]
    for h,arch,route in product(HOSTS,ARCH,PATHS):
        r=next(r for r in rows if r['host']==h and r['arch']==arch and r['route']==route and r['condition']=='intact')
        p=ROOT/'test'/h;net=hmodel.Model(arch=='loop');net.load_state_dict(torch.load(p/'weights'/(r['id']+'.pt'),map_location='cpu',weights_only=True))
        with torch.no_grad():
            prob=cpu_joint(net,neutral);error=float(np.max(np.abs(structure(prob)-r['obs']['struct'])))
            x=torch.tensor([encode(q) for q in exam[:12]]);target=torch.tensor([[37+a,39+b,39+c] for a,b,c in ex.CAND])
            y=target.repeat(len(x),1);seq=torch.cat((x.repeat_interleave(32,0),y[:,:2]),1)
            logp=net(seq,True).log_softmax(-1).gather(-1,y[:,None,:,None].expand(-1,4,-1,-1)).squeeze(-1).sum(-1).reshape(len(x),32,4).transpose(1,2)
            orig=np.load(p/'register'/(r['id']+'.npz'))['logp'][:len(x)]
            nerr=float(abs(orig-logp.numpy()).max());assert error<.0001 and nerr<.0003
        checks.append(dict(host=h,id=r['id'],arch=arch,route=route,structure_error=error,sequence_error=nerr))
    write(ROOT/'verification.json',dict(seed_commit=sha(ROOT/'forecast/seal.json'),prediction_commit=sha(ROOT/'decisions/seal.json'),
        register_new_unique=len(sets[-1]),neutral_new_unique=len(tkeys),neutral_overlap_dev_training=neutral_seen,replay=checks))
    print('CPU replay',len(checks),'max',max(x['structure_error'] for x in checks),max(x['sequence_error'] for x in checks))
if __name__=='__main__':main()
