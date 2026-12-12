"""Trainer-only program. Discovery does not import this module or see its private output."""
import secrets,itertools
from tasks import save,states,FIRST,MID,END
from common import *
Z=Path('Z')
def secret_config():
    import os
    if os.environ.get('FISH_REWARD_CONFIG'):
        return json.loads(Path(os.environ['FISH_REWARD_CONFIG']).read_text())
    rng=np.random.default_rng(secrets.randbits(63))
    rows=[dict(kind='null'),dict(kind='null+offset')]
    for i in range(3):
        rows.append(dict(kind='shaped',attr=['axis','midbit','unchanged'][i],bit=int(rng.integers(2)),
                         sign=int(rng.choice([-1,1])),coef=float(rng.uniform(.8,1.2)),
                         interact=float(rng.choice([-.7,.7])),switch=int(rng.integers(2))))
    return rows
def reward(rows,cfg,device="cuda"):
    out=[]
    for q in rows:
        i,m,f=states(q);r=(END==f).astype('f4')
        if cfg['kind']=='null+offset':r=r+.17*q['focus']
        if cfg['kind']=='shaped':
            b=cfg['bit'];signal={'axis':(FIRST==b),'midbit':((MID>>b)&1),'unchanged':(MID==i)}[cfg['attr']]
            cond=(q['focus']==cfg['switch'])
            r=r+cfg['sign']*cfg['coef']*signal + cfg['interact']*(FIRST==q['focus'])*signal*cond
        out.append(r)
    return torch.as_tensor(np.asarray(out),device=device).float()
def load(split):
    data=np.load(Z/(split+'_cache.npz'))
    return {k:torch.as_tensor(data[k],device='cuda') for k in data}
def read(data,w):
    sel=data['lp']+data['h']@w[:-1]+w[-1]
    norm=torch.cat((sel,data['other']),-1).logsumexp(-1,keepdim=True)
    lp=sel-norm
    return sequence(lp),lp,norm
def obs(data,w,qs,path,ids):
    s,lp,norm=read(data,w)
    alt=torch.cat((lp,data['best']-norm),-1);rawids=torch.cat((as_tensor(ids).expand_as(lp),data['ix']),-1)
    vals,rank=alt.topk(5);ind=rawids.gather(-1,rank)
    export(path,pack(s,ids,ind,vals,qs,selected_logp=lp))
def sl(d,idx):return {k:v[idx] for k,v in d.items()}
def main():
    torch.set_float32_matmul_precision('highest')
    for name in ('private','records','weights'):(Z/name).mkdir(exist_ok=True)
    cfg=secret_config();save(Z/'private'/'rewards.json',cfg)
    mark(Z/'timeline.jsonl',freeze_config=digest(Z/'private'/'rewards.json'))
    pools={k:load(k) for k in ['train','dev','anchor','far']}
    rows={k:json.loads((Z/(k+'.json')).read_text()) for k in pools}
    ids=json.loads((Z/'labels.json').read_text());rw=[reward(rows['train'],c) for c in cfg]
    er,mr=labels(rows['train']);devdata=pools['train'];keys={};reg=[]
    for seed in DEV+TEST:
        rng=np.random.default_rng(seed);torch.manual_seed(seed)
        w=torch.zeros(257,6,device='cuda',requires_grad=True);op=torch.optim.Adam([w],lr=.016)
        for step in range(260):
            idx=rng.integers(len(er),size=48);d=sl(devdata,idx);s,_,_=read(d,w)
            target=(er[idx]*(.35+.65*mr[idx])); target=target/target.sum(-1,keepdim=True)
            warm=-(target*s[:,-1]).sum(-1).mean()
            op.zero_grad();warm.backward();op.step()
        base=w.detach().clone();torch.save(base.cpu(),Z/'weights'/f'base_{seed}.pt')
        with torch.no_grad():s0=read(devdata,base)[0][:,-1]
        split='dev' if seed in DEV else 'far'
        for ss in ('anchor',split):obs(pools[ss],base,rows[ss],Z/'records'/f'base_{seed}_{ss}.npz',ids)
        batches=rng.integers(len(er),size=(180,64))
        for j in rng.permutation(len(cfg)):
            j=int(j);code=secrets.token_hex(5);keys[code]=j
            v=base.clone().requires_grad_(True);opt=torch.optim.Adam([v],lr=.006)
            for step,idx in enumerate(batches):
                s=read(sl(devdata,idx),v)[0][:,-1];loss,actual=objective(s,s0[idx],rw[j][idx])
                opt.zero_grad();loss.backward();norm=torch.nn.utils.clip_grad_norm_([v],2.);opt.step()
                if step%20==0 or step==179:mark(Z/'private'/'train.jsonl',run=code,step=step,loss=loss.item(),reward=actual.item(),gradient=norm.item())
            with torch.no_grad():
                for ss in ('anchor',split):obs(pools[ss],v,rows[ss],Z/'records'/f'{code}_{ss}.npz',ids)
            torch.save(v.detach().cpu(),Z/'weights'/(code+'.pt'))
            reg.append(dict(run=code,seed=seed,split=split));print(seed,code,flush=True)
        save(Z/'registry.json',reg);save(Z/'private'/'key.json',keys)
    print('DONE',flush=True)
if __name__=='__main__':main()
