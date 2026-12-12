"""Dev-only follow-up on Ouro. Test whether a nonlinear readout can recover basic task competence."""
from ztrain import load,read,sl
from common import *
from tasks import states,save
p=Path('Z');torch.manual_seed(6137);rng=np.random.default_rng(6137)
t=load('train');d=load('dev');tr=json.loads((p/'train.json').read_text());dv=json.loads((p/'dev.json').read_text());ids=json.loads((p/'labels.json').read_text())
def network(h):
    return model(h)
def response(data):
    v=data['lp']+network(data['h']);norm=torch.cat((v,data['other']),-1).logsumexp(-1,keepdim=True);lp=v-norm
    pred=torch.cat((lp,data['best']-norm),-1);vals,rank=pred.topk(5)
    return sequence(lp),torch.cat((as_tensor(ids).expand_as(lp),data['ix']),-1).gather(-1,rank),vals
result=[]
for width in [0,160]:
    model=(torch.nn.Linear(256,6) if not width else torch.nn.Sequential(torch.nn.Linear(256,width),torch.nn.LayerNorm(width),torch.nn.GELU(),torch.nn.Linear(width,6))).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.0025)
    er,mr=labels(tr);y=er*(.35+.65*mr);y/=y.sum(-1,keepdim=True)
    for step in range(1,701):
        idx=rng.integers(len(y),size=64);s,_,_=response(sl(t,idx));loss=-(y[idx]*s[:,-1]).sum(-1).mean()
        opt.zero_grad();loss.backward();opt.step()
        if step in (200,400,700):
            with torch.no_grad():
                row=dict(width=width,step=step)
                for name,dat,rows in [('train',sl(t,slice(0,128)),tr[:128]),('dev',d,dv)]:
                    s,i,v=response(dat);obs=pack(s,ids,i,v,rows)
                    row[name]=float(obs['answer_correct'][:,-1].float().mean());row[name+'_valid']=float(obs['valid_mass'][:,-1].mean())
                result.append(row)
    print(width,result[-1],flush=True)
save(p/'head_diagnostic.json',result)
