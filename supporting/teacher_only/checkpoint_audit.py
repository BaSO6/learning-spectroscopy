"""Independently recompute native log probabilities with separate teacher-forced passes per trace."""
import sys
import numpy as np
import torch
import hmodel
from tasks import CAND,encode
from readout import *
def main():
    torch.set_num_threads(1);hmodel.VOCAB=64;results=[]
    for host in HOSTS:
        p=ROOT/host;qs=load(p/'far.json')[:4];reg=load(p/'registry.json');seed=min(r['seed'] for r in reg if r['split']=='far')
        chosen=[('base_'+str(seed),True),('teacher0_'+str(seed),True),('teacher1_'+str(seed),True)]
        for a in ARMS:
            for arch in ARCHS:
                r=next(r for r in reg if r['seed']==seed and r['arm']==a and r['arch']==arch)
                chosen.append((r['id'],arch=='loop'))
        q=torch.tensor([encode(x) for x in qs]);target=torch.tensor([[37+a,39+b,39+c] for a,b,c in CAND])
        b=len(q);y=target.repeat(b,1);i=torch.cat((q[:,None].expand(-1,32,-1).reshape(-1,8),y[:,:2]),1)
        for name,shared in chosen:
            model=hmodel.Model(shared);model.load_state_dict(torch.load(p/'weights'/(name+'.pt'),map_location='cpu',weights_only=True))
            with torch.no_grad():cond=model(i,True).log_softmax(-1);s=cond.gather(-1,y[:,None,:,None].expand(-1,4,-1,-1)).squeeze(-1).sum(-1).reshape(b,32,4).transpose(1,2)
            d=np.load(p/'readouts'/f'{name}_far.npz')
            e=float(abs(s.numpy()-d['logp'][:b]).max());assert e<.0003,e
            # Native greedy outcome, including out-of-grammar failures.
            top=cond.argmax(-1);match=(top==y[:,None,:]).all(-1).reshape(b,32,4)
            f=torch.tensor([states(v)[2] for v in qs])
            ok=(match&(target[:,2][None,:,None]==(39+f[:,None,None]))).any(1)
            assert np.array_equal(ok.numpy(),d['correct'][:b])
            results.append(dict(host=host,id=name,max_native_error=e))
    write(ROOT/'checkpoint_audit.json',dict(n=len(results),probabilities=len(results)*4*4*32,checks=results))
    print('Native check',len(results),max(r['max_native_error'] for r in results))
if __name__=='__main__':main()
