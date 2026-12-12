"""After reveal, distinguish component erasure from cross-episode identification."""
from collections import defaultdict
import itertools
import numpy as np
import experiment as exp
from model import ROOT,bit_tuple


def main():
    out={}
    for run in (ROOT,ROOT/'reciprocal'):
        key={r['id']:r for r in exp.iter_rows(run/'row-key.jsonl.gz')}
        store=defaultdict(dict)
        for r in exp.iter_rows(run/'predictions.jsonl.gz'):
            k=key[r['id']]
            store[k['arm'],k['init'],k['seed'],k['t']][k['mask']]=r['obs']
        training=(0,3,5,6) if run==ROOT else (1,2,4,7)
        unseen=sorted(set(range(8))-set(training))
        X=np.array([[1,*bit_tuple(m)] for m in training])
        for arm in exp.ARMS:
            grid=defaultdict(list)
            for group in store:
                aa,i,s,t=group
                if aa!=arm or t:continue
                directions=[]
                for tt in (0,64):
                    v=store[arm,i,s,tt]
                    # The matched calibration gets four additional physical histories from this same block.
                    B=np.linalg.solve(X,np.array([v[m] for m in training]))
                    directions.append(np.linalg.norm(B[1:],axis=1))
                    pred=np.linalg.lstsq(B[1:].T,(np.array([v[m] for m in unseen])-B[0]).T,rcond=None)[0].T
                    err=np.abs(pred-np.array([bit_tuple(m) for m in unseen])).max()
                    sv=np.linalg.svd(B[1:],compute_uv=False)
                    grid[f'maximum_coefficient_error_{tt}'].append(err)
                    grid[f'minimum_singular_value_{tt}'].append(sv[-1])
                    grid[f'recovered_all_bits_{tt}'].append(np.array_equal(pred>.5,np.array([bit_tuple(m) for m in unseen])))
                grid['sensitivity_remaining_after_suffix'].append(directions[1]/directions[0])
            out[run.name+'/'+arm]=dict(n=len(grid['sensitivity_remaining_after_suffix']),
                    mean_remaining_sensitivity=np.mean(grid['sensitivity_remaining_after_suffix'],axis=0).tolist(),
                    global_max_abs_error64=max(grid['maximum_coefficient_error_64']),
                    worst_smallest_singular64=min(grid['minimum_singular_value_64']),
                    entire_tuple_correct64=np.mean(grid['recovered_all_bits_64']))
    exp.save(ROOT/'geometry-audit.json',out)
    print(out)


if __name__=='__main__':main()
