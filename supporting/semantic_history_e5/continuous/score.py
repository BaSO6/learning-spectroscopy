"""Score held-out readouts, single-axis causal contrasts and crossed group uncertainties."""
import json
import numpy as np
import run


def data_arrays():
    bank={}
    for line in (run.HERE/"records.jsonl").read_text().splitlines():
        r=json.loads(line)
        k=(r["arm"],r["t"],r["init"],r["episode"])
        assert k not in bank
        bank[k]=r
    ni,ne=len(run.TEST_INITS),len(run.TEST_EPS)
    assert len(bank)==ni*ne*len(run.ARMS)*2
    def fetch(arm,t,field):
        return np.array([bank[arm,t,i,e][field] for i in run.TEST_INITS for e in run.TEST_EPS])
    return fetch


def crossed():
    rng=np.random.default_rng(971839)
    ni,ne=len(run.TEST_INITS),len(run.TEST_EPS)
    w=(rng.multinomial(ni,[1/ni]*ni,size=2400)[:,:,None]*rng.multinomial(
        ne,[1/ne]*ne,size=2400)[:,None,:]).reshape(-1,ni*ne)/(ni*ne)
    return np.concatenate([np.full((1,ni*ne),1/(ni*ne)),w])


def interval(draws):
    return dict(value=draws[0].tolist(),ci95=np.quantile(draws[1:],[.025,.975],axis=0).tolist(),
        familywise_ci_for_three=np.quantile(draws[1:],[.025/3,1-.025/3],axis=0).tolist())


def score(y,p,accuracy,w):
    beta,output=y[:,:8],p[:,:8]
    def mean(x):
        return w@x.mean(axis=1)
    true=mean(beta)
    pred=mean(output)
    vy=mean(beta**2)-true**2
    vp=mean(output**2)-pred**2
    cxy=mean(beta*output)-true*pred
    mae=mean(abs(beta-output))
    prior=mean(abs(.5-beta))
    shuffle=np.abs(beta[:,:,None,:]-output[:,None,:,:]).mean(axis=(1,2))
    mse=mean((beta-output)**2)
    matrix=((p[:,11:]-p[:,8:11])/.4).transpose(0,2,1)
    jac=np.einsum("bi,ijk->bjk",w,matrix)
    singular=np.linalg.svd(jac,compute_uv=False)
    metrics=dict(mae=interval(mae),prior_mae=interval(prior),improvement_prior=interval(prior-mae),
        shuffled_mae=interval(w@shuffle),improvement_shuffle=interval(w@shuffle-mae),r2=interval(1-mse/vy),
        pearson=interval(cxy/np.sqrt(vy*vp)),response_matrix=interval(jac),
        response_singular=interval(singular),response_condition=interval(singular[:,0]/singular[:,-1]),
        ordinary_accuracy=interval((w@accuracy[:,:8].mean(1))))
    return metrics,mae


def main():
    run.verify_seal()
    fetch=data_arrays()
    w=crossed()
    metrics={}
    mae={}
    for t in run.DELAYS:
        for arm in run.ARMS:
            k=f"{arm}_{t}"
            metrics[k],mae[arm,t]=score(fetch(arm,t,"beta"),fetch(arm,t,"pred"),fetch(arm,t,"acc"),w)
            print(k,"mae",np.round(metrics[k]["mae"]["value"],4),"R2",np.round(metrics[k]["r2"]["value"],3),
                "s",np.round(metrics[k]["response_singular"]["value"],3))
        metrics[f"posthoc_minus_prospective_mae_{t}"]=interval(mae["posthoc",t]-mae["prospective",t])
    axes_pass=np.array(metrics["prospective_64"]["improvement_prior"]["familywise_ci_for_three"])[0]>0
    rank_pass=metrics["prospective_64"]["response_singular"]["value"][-1]>.1
    split={}
    p=fetch("prospective",64,"pred")[:,:8,:]
    y=fetch("prospective",64,"beta")[:,:8,:]
    for j,i in enumerate(run.TEST_INITS):
        sl=slice(j*len(run.TEST_EPS),(j+1)*len(run.TEST_EPS))
        split[str(i)]=np.abs(p[sl]-y[sl]).mean((0,1)).tolist()
    result=dict(axis_names=["pair_distance","hidden_energy","class_weight"],axes_pass=axes_pass.tolist(),
        rank_pass=bool(rank_pass),pass_primary=bool(np.all(axes_pass) and rank_pass),metrics=metrics,
        n_random_vectors_per_arm_delay=len(run.TEST_INITS)*len(run.TEST_EPS)*8,by_test_init_mae=split,
        sha256_records=run.sha(run.HERE/"records.jsonl"),sha256_frozen=run.sha(run.HERE/"freeze.json"))
    run.write(run.HERE/"results.json",result)


if __name__=="__main__":
    main()
