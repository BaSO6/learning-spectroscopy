"""Independent autograd replay of all coefficient interventions in one episode per test center."""
import json
import numpy as np
import torch
from torch.nn import functional as F
import run


def replay(theta,x,beta):
    states=[]
    y=(torch.arange(32)//2%2).expand(len(theta),-1)
    for t,data in enumerate(x):
        theta=theta.detach().requires_grad_()
        logits,h=run.shared.numeric(theta,data)
        ce=F.cross_entropy(logits.transpose(1,2),y,reduction="none")
        if t<4:
            weight=1+1.6*(beta[:,2,None]-.5)*(2*y-1)
            geometry=(h[:,::2]-h[:,1::2]).square().sum(-1).mean(-1)
            terms=(ce*weight).mean(1)+.5*beta[:,0]*geometry+.5*beta[:,1]*h.square().sum(-1).mean(1)
            lr=.35
        else:
            terms=ce.mean(-1)+.1*h.square().sum(-1).mean(1)
            lr=.08
        gradient=torch.autograd.grad(terms.sum(),theta)[0]
        theta=(theta-lr*gradient).detach()
        if t in (3,67):
            states.append(theta)
    return states


def main():
    run.verify_seal()
    results=json.loads((run.HERE/"results.json").read_text())
    assert results["sha256_records"]==run.sha(run.HERE/"records.jsonl")
    models=torch.load(run.HERE/"readers.pt",weights_only=True)
    raw_indices={i:e for i,e in zip(run.TEST_INITS,run.TEST_EPS[::2])}
    comparisons={}
    n=0
    beta_values=[]
    for line in (run.HERE/"records.jsonl").read_text().splitlines():
        r=json.loads(line)
        i,e,arm,t=r["init"],r["episode"],r["arm"],r["t"]
        if e!=raw_indices[i]:
            continue
        key=(i,e,arm)
        if key not in comparisons:
            start=run.initial(i,e).double().expand(14,-1)
            x=run.bank((e,)).double().expand(-1,14,-1,-1)
            beta=run.test_betas(i,e).double()
            delta=models[arm]["offset"].double()
            st=replay(start+delta if arm=="prospective" else start,x,beta)
            comparisons[key]=st
        st=comparisons[key][run.DELAYS.index(t)].numpy()
        theta_error=float(np.abs(np.array(r["endpoints"])-st).max())
        offset=models[arm]["offset"].numpy().astype(float) if arm=="posthoc" else 0.
        theta=st+offset
        m=models[arm]["readers"][run.DELAYS.index(t)]
        q=run.probes().numpy().astype(float)
        h=np.tanh(np.einsum("nd,bhd->bnh",q,theta[:,:24].reshape(-1,4,6))+theta[:,None,24:28])
        values=(h*theta[:,None,28:]).sum(-1)
        computed=(values-m["mu"].numpy())/m["sd"].numpy()@m["weights"].numpy()+m["ym"].numpy()
        err=float(abs(computed-np.array(r["pred"])).max())
        beta_values.append([theta_error,err])
        n+=len(r["beta"])
    max_e,max_p=np.max(beta_values,axis=0)
    assert n==8*14*3*2 and max_e<1e-5 and max_p<.001
    null=json.loads((run.HERE/"null.json").read_text())
    assert max(max(v) for v in null.values())<1e-6
    result=dict(checked_arm_time_endpoints=n,independent_replay="float64 torch.autograd + NumPy probe/readout",
                max_parameter_error=float(max_e),max_predicted_coefficient_error=float(max_p),null_spread=null)
    run.write(run.HERE/"verification.json",result)
    print(result,flush=True)


if __name__=="__main__":
    main()
