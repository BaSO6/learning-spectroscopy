"""Independently reconstruct stored probabilities, export the requested per-question paired records."""
import csv,gzip,json,hashlib
from pathlib import Path
import numpy as np
from tasks import indices,states
from discovery import obs,load,sha
def sequence(lp):
    shape=lp.shape[:2];s=lp[:,:,0,:2,None,None]+lp[:,:,1:3,None,2:].transpose(0,1,2,4,3)+lp[:,:,3:,2:].reshape(*shape,2,4,4)
    return s.reshape(*shape,32)
def main():
    totals={}
    for directory in ('H','Z','replication/Z'):
        p=Path(directory);rows=load(p/'registry.json');count=0;error=0;native=0;ids=[37,38,39,40,41,42] if directory=='H' else load(p/'labels.json')
        samples=0;labels=load(p/'private'/'key.json')
        with gzip.open(p/'paired_readout.csv.gz','wt',encoding='utf8',newline='') as file:
            w=csv.writer(file);w.writerow(['run','architecture','seed','reward_label_after_reveal','split','question_id','depth','right_trace','wrong_trace','base_logp_right','base_logp_wrong','post_logp_right','post_logp_wrong','base_p_right','base_p_wrong','post_p_right','post_p_wrong','base_free_correct','post_free_correct','base_free_valid','post_free_valid','post_valid_mass'])
            for r in rows:
                ss=r['split'];qs=load(p/(ss+'.json'));run=r['run'];a=obs(p,run,ss);b=obs(p,'base_'+str(r['seed']),ss);ls=a['logp']
                lp=a['node_logp'][...,ids] if 'node_logp' in a else a['selected_logp']
                e=np.abs(ls-sequence(lp)).max();error=max(error,float(e));assert e<1e-4
                assert np.isfinite(ls).all() and a['valid_mass'].max()<=1.00001
                assert (np.diff(a['top_logp'],axis=-1)<=0).all()
                jj,kk=np.array([indices(q) for q in qs]).T;bb=b['logp']
                ac,bc,al,bl,vm=[x for x in [a['answer_correct'],b['answer_correct'],a['legal'],b['legal'],a['valid_mass']]]
                if directory=='Z':
                    import torch
                    wt=torch.load(p/'weights'/(run+'.pt'),map_location='cpu',weights_only=True).numpy()
                    d=np.load(p/(ss+'_cache.npz'));h=d['h'][:6].astype('f8');z=d['lp'][:6]+np.einsum('...i,ij->...j',h,wt[:-1],optimize=False)+wt[-1]
                    n=np.logaddexp(np.logaddexp.reduce(z,axis=-1,keepdims=True),d['other'][:6])
                    assert np.isfinite(z-n).all()
                    native=max(native,float(abs(lp[:6]-(z-n)).max()));assert native<.0003
                for i,q in enumerate(qs):
                    for depth in range(4):
                        v=[float(bb[i,depth,jj[i]]),float(bb[i,depth,kk[i]]),float(ls[i,depth,jj[i]]),float(ls[i,depth,kk[i]])]
                        w.writerow([run,r.get('arch','ouro-head' if directory=='Z' else 'loop'),r['seed'],labels[run],ss,q['id'],depth+1,jj[i],kk[i],*v,*np.exp(v),int(bc[i,depth]),int(ac[i,depth]),int(bl[i,depth]),int(al[i,depth]),float(vm[i,depth])])
                        count+=1
                samples+=ls.size
        seals=load(p/'predictions'/'manifest.json') if directory!='H' else {}
        assert all(sha(p/'predictions'/(r+'.npz'))==c['sha256'] for r,c in seals.items())
        totals[directory]=dict(rows=count,runs=len(rows),number_of_post_trace_logprobs=samples,max_sequence_error=error,head_rebuild_max_error=native if directory=='Z' else None)
    Path('audit.json').write_text(json.dumps(totals,indent=2));print(totals)
if __name__=='__main__':main()
