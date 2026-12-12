"""Post hoc per-trajectory infinitesimal Jacobian to check for a scalar bottleneck."""
import json
import numpy as np
import torch
import run


def main():
    run.verify_seal()
    weights=torch.load(run.HERE/"readers.pt",weights_only=True)
    batches=run.bank(run.TEST_EPS).double()
    beta_start=.5
    records={}
    for arm in run.ARMS:
        record={k:[] for k in run.DELAYS}
        delta=weights[arm]["offset"].double()
        for i in run.TEST_INITS:
            initial=torch.stack([run.initial(i,e) for e in run.TEST_EPS]).double()
            beta=torch.full((len(run.TEST_EPS),3),beta_start,dtype=torch.float64,requires_grad=True)
            states=run.trajectory(initial,batches,beta,arm,delta)
            for t,st,m in zip(run.DELAYS,states,weights[arm]["readers"]):
                theta=st+delta if arm=="posthoc" else st
                logits,_=run.shared.numeric(theta,run.probes().double())
                features=logits[...,1]-logits[...,0]
                pred=(features-m["mu"].double())/m["sd"].double()@m["weights"].double()+m["ym"].double()
                contrasts=[torch.autograd.grad(pred[:,j].sum(),beta,retain_graph=True)[0] for j in range(3)]
                jac=torch.stack(contrasts,1)
                record[t].append(jac.numpy())
        for t,groups in record.items():
            jac=np.concatenate(groups)
            s=np.linalg.svd(jac,compute_uv=False)
            records[f"{arm}_{t}"]={
                "n_cells":len(jac),"n_min_singular_gt_0.1":int(sum(s[:,-1]>.1)),
                "range_smallest_singular":np.quantile(s[:,-1],[0,.25,.5,.75,1]).tolist(),
                "average_jacobian":jac.mean(0).tolist(),"per_cell_singular_values":s.tolist(),
                "median_condition":float(np.median(s[:,0]/s[:,-1]))}
    run.write(run.HERE/"local-rank.json",dict(beta=[beta_start]*3,records=records))
    print({k:v for k,v in records["prospective_64"].items() if k!="per_cell_singular_values"})


if __name__=="__main__":
    main()
