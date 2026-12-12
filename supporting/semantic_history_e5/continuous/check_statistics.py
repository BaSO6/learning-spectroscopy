"""Recompute the frozen score with direct sums, independently of BLAS and score.py."""
import json
import numpy as np
import run


def main():
    result=json.loads((run.HERE/"results.json").read_text())
    lines=[json.loads(s) for s in (run.HERE/"records.jsonl").read_text().splitlines()]
    index={(r["arm"],r["t"],r["init"],r["episode"]):r for r in lines}
    rng=np.random.default_rng(971839)
    ni,ne=len(run.TEST_INITS),len(run.TEST_EPS)
    bins_i=rng.multinomial(ni,[1/ni]*ni,size=2400)
    bins_e=rng.multinomial(ne,[1/ne]*ne,size=2400)
    w=np.concatenate([np.ones((1,ni,ne)),bins_i[:,:,None]*bins_e[:,None,:]]).reshape(-1,ni*ne)/(ni*ne)
    def avg(arr):
        return np.einsum("bi,i...->b...",w,arr,optimize=False)
    errs=[]
    def check(ref, draws):
        for k,v in (("value",draws[0]),("ci95",np.quantile(draws[1:],[.025,.975],axis=0)),
                    ("familywise_ci_for_three",np.quantile(draws[1:],[.025/3,1-.025/3],axis=0))):
            errs.append(float(np.max(abs(np.array(ref[k])-v))))
    for t in (0,64):
        arm_mae={}
        for arm in run.ARMS:
            rows=[index[arm,t,i,e] for i in run.TEST_INITS for e in run.TEST_EPS]
            ys=np.array([r["beta"] for r in rows])
            ps=np.array([r["pred"] for r in rows])
            assert np.allclose(ys[:,:4]+ys[:,4:8],1) and np.allclose(ys[:,11:14]-ys[:,8:11],.4*np.eye(3))
            finite=avg(((ps[:,11:14]-ps[:,8:11])/.4).transpose(0,2,1))
            s=np.linalg.svd(finite,compute_uv=False)
            y,p=ys[:,:8],ps[:,:8]
            resid_abs=avg(abs(p-y).mean(1))
            var_y=avg(np.mean(y**2,1))-avg(y.mean(1))**2
            var_p=avg(np.mean(p**2,1))-avg(p.mean(1))**2
            shuffled=avg(np.abs(y[:,:,None,:]-p[:,None,:,:]).mean((1,2)))
            prior=avg(np.abs(y-.5).mean(1))
            calc=dict(mae=resid_abs,prior_mae=prior,improvement_prior=prior-resid_abs,shuffled_mae=shuffled,
                     improvement_shuffle=shuffled-resid_abs,r2=1-avg(((p-y)**2).mean(1))/var_y,
                     pearson=(avg((p*y).mean(1))-avg(p.mean(1))*avg(y.mean(1)))/np.sqrt(var_y*var_p),
                     response_matrix=finite,response_singular=s,response_condition=s[:,0]/s[:,-1],
                     ordinary_accuracy=avg(np.array([r["acc"] for r in rows])[:,:8].mean(1)))
            for metric,draws in calc.items():
                check(result["metrics"][f"{arm}_{t}"][metric],draws)
            arm_mae[arm]=resid_abs
        check(result["metrics"][f"posthoc_minus_prospective_mae_{t}"],arm_mae["posthoc"]-arm_mae["prospective"])
    assert max(errs)<1e-10
    out=dict(checks=len(errs),max_absolute_discrepancy=max(errs),bootstrap=2400,
             recomputation="Direct NumPy einsum without BLAS; same fixed resampling draws, all metrics")
    run.write(run.HERE/"statistics-check.json",out)
    print(out)


if __name__=="__main__":
    main()
