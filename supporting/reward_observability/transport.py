"""Follow-up held-model check of the old three-term attention predictor under whole-network training."""
from common import *
from tasks import encode,save
from hmodel import Model,AX,ST,seqlog
p=Path('H')
def internal(net,x):
    h=net.emb(x)+net.pos[:x.shape[1]]
    for j in range(3):h=net.layers[j%len(net.layers)](h)
    l=net.layers[3%len(net.layers)];b,n,w=h.shape
    q,k,v=l.qkv(l.norm(h)).reshape(b,n,3,4,-1).permute(2,0,3,1,4)
    score=(q@k.transpose(-1,-2))/(q.shape[-1]**.5)
    a=score.masked_fill(torch.ones(n,n,device=x.device).triu(1).bool(),-torch.inf).softmax(-1)
    def downstream(u):
        t=h+l.out(u.transpose(1,2).reshape(b,n,w));return net.head((t+l.ff(t))[:,-3:])
    return a,v,downstream
def main():
    reg=json.loads((p/'registry.json').read_text());q=json.loads((p/'far.json').read_text())[:48];dev='cuda';result=[]
    x=as_tensor([encode(a) for a in q])
    x=torch.cat((x[:,None].expand(-1,8,-1),as_tensor(np.repeat(AX,4))[None,:,None].expand(len(x),-1,-1),as_tensor(ST*2)[None,:,None].expand(len(x),-1,-1)),2).flatten(0,1)
    for r in reg:
        if r['split']!='far':continue
        m=Model(r['arch']=='loop').cuda();b=Model(True).cuda()
        m.load_state_dict(torch.load(p/'weights'/(r['run']+'.pt'),map_location=dev,weights_only=True));b.load_state_dict(torch.load(p/'weights'/f'base_{r["seed"]}.pt',map_location=dev,weights_only=True))
        with torch.no_grad():
            a0,v0,stage=internal(b,x);a,v,trained=internal(m,x);head=a0@v0
            dk=(a-a0)@v0;dv=a0@(v-v0);cross=(a-a0)@(v-v0)
            zs=[stage(head),stage(head+dk+dv),stage(head+dk+dv+cross),trained(a@v)]
            native=m(x)[:,0];native_base=b(x)[:,0]
            pa=zs[-1].softmax(-1);metrics=[float((z.softmax(-1)-pa).abs().sum(-1).mean()/2) for z in zs[:3]]
            result.append(dict(run=r['run'],tv=metrics,internal_error=float((head+dk+dv+cross-a@v).abs().max()),max_native=float((native-zs[-1]).abs().max()),max_base=float((native_base-zs[0]).abs().max())))
    save(p/'transport.json',result)
if __name__=='__main__':main()
