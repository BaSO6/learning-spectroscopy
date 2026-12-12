"""Conditional on valid reports, compare decoded XOR against the training parity shortcut."""
import numpy as np
import experiment as exp
from model import ROOT,bit_tuple


def main():
    out={}
    for run,even in ((ROOT,True),(ROOT/'reciprocal',False),(ROOT/'structured',False)):
        k={r['id']:r for r in exp.iter_rows(run/'row-key.jsonl.gz')} if run.name!='structured' else {}
        cells={}
        for r in exp.iter_rows(run/'predictions.jsonl.gz'):
            item=k[r['id']] if k else r
            if item['t']!=64:continue
            true=bit_tuple(item['mask'])
            if sum(true)%2==int(not even):continue
            pred=exp.parse(r['words'])
            key='/'.join((run.name,item['arm'],r.get('reader','joint')))
            cell=cells.setdefault(key,[])
            if min(pred)<0:continue
            hit_dev=sum(pred)%2==int(not even)
            xor=pred[0]^pred[1]
            shortcut=true[2] if even else 1-true[2]
            cell.append((hit_dev,xor==true[2],xor==shortcut))
        for key,cell in cells.items():
            rates=np.mean(cell,axis=0).tolist()
            out[key]=dict(n_valid=len(cell),generation_in_dev_parity=rates[0],
                predicted_xor_equals_true_aux=rates[1],predicted_xor_follows_dev_mapping=rates[2])
    exp.save(ROOT/'parity-audit.json',out)
    print(out)
if __name__=='__main__':main()
