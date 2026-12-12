from verify import cpu_joint
from sym_score import *
def main():
    rr=records('test',True);r=load(SROOT/'results.json')
    f=r['forecast']['loop_prompt_prompt_MI'];d=effect(rr,'loop','prompt')[:,:,0];byseed=d[:,1]-d[:,0]
    oldhat=np.array(load(ROOT/'forecast/interventions.json')['changes']['loop_prompt'])[:,0]
    oldgain=mean((d-oldhat.mean())**2)-mean((d-oldhat[None,:])**2)
    note=load(SROOT/'forecast/direction_commit.json')
    assert sha(SROOT/'direction_note.txt')==note['direction_note'] and sha(SROOT/'forecast/seal.json')==note['model_forecast']
    torch.set_num_threads(2);nq=np.load(SROOT/'banks/test.npy');replay=[];newq={tuple(v) for v in nq};collisions=0
    for h in HOSTS:
        for seed in SSEED['test'][h]:
            q=np.load(SROOT/'test'/h/'private'/str(seed)/'pool.npz')['q']
            assert not newq&{tuple(v) for v in q}
        for arch in ARCH:
            a=next(v for v in rr if v['host']==h and v['arch']==arch and v['condition']=='intact')
            m=hmodel.Model(arch=='loop');wp=SROOT/'test'/h/'weights'/(a['id']+'.pt');m.load_state_dict(torch.load(wp,map_location='cpu',weights_only=True))
            with torch.no_grad():z=structure(cpu_joint(m,nq))
            de=float(np.max(np.abs(z-a['obs']['struct'])));assert de<.0001
            replay.append(dict(id=a['id'],error=de))
    # A separate baseline-free, polarity-aligned summary verifies that matching did not simply remove the taught preference.
    b=banked(rr);seeds=sorted(set(v['seed'] for v in rr));strength={}
    for a,p in product(ARCH,PATHS):
        val=[b[s,a,p,1,'intact']['obs']['y'][-1]-b[s,a,p,0,'intact']['obs']['y'][-1] for s in seeds]
        strength[a+'_'+p]=dict(mean=mean(val),ci=ci(val),positive=int(np.sum(np.array(val)>0)))
    write(SROOT/'verification.json',dict(old_direction_replication=bool(mean(byseed)>0 and perm(byseed)<=.05),
        old_point_MSE_gain=oldgain,p=perm(byseed),same_sign_seeds=int((byseed>0).sum()),native_replay=replay,strength=strength))
if __name__=='__main__':main()
