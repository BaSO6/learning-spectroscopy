"""Sensitivity with the original four development centers, removing duplicate and previously seen exact prompts."""
from calibrate_read import C
from readout import *
from tasks import encode
from analyze import twosided,hit
def main():
    previous={tuple(encode(q)) for h in HOSTS for ss in ['dev','near','far'] for q in load(ROOT/h/(ss+'.json'))}
    far=load(C/'huawei/far.json');keep=[];unique=set()
    for i,q in enumerate(far):
        x=tuple(encode(q))
        if x not in previous and x not in unique:keep.append(i)
        unique.add(x)
    assert load(C/'zenith/far.json')==far
    rules=load(C/'rule.json')['rules'];blind=load(C/'blind.json');lab={k:v for h in HOSTS for k,v in load(C/h/'private/key.json').items()}
    ij=identifiers([far[k] for k in keep]);values={};base={}
    def feature(path):
        with np.load(path) as d:x=d['logp'][keep]
        i=np.arange(len(x))[:,None];j,k=ij
        return (x[i,:,j]-x[i,:,k]).mean(1).mean(0,dtype='f8')
    for name,r in blind.items():
        h,s=r['host'],r['seed'];pp=C/h/'readouts'
        if (h,s) not in base:base[h,s]=feature(pp/f'base_{s}.npz')
        values[name]=feature(pp/(name+'.npz'))-base[h,s]
    result={}
    for arm in ('teacher','sham'):
        for arch in ARCHS:
            rows=[r for r in blind.values() if r['arm']==arm and r['arch']==arch]
            per={}
            for r in rows:
                n=r['id'];refs=[values[x['id']] for x in blind.values() if x['seed']==r['seed'] and x['arch']==arch and x['arm']=='reference']
                choices=classify(values[n]-np.mean(refs,0),np.array(rules[arch]['calibrated']))
                l=lab[n];per.setdefault(r['seed'],[]).append([hit(choices[k],l) for k in ('last','all')])
            acc=np.array(list(per.values())).mean(1);result[arm+'_'+arch]={'correct':(acc.sum(0)*2).tolist(),'p':[twosided(x-.5) for x in acc.T]}
    write(C/'question_overlap.json',dict(generated=len(far),unique=len(unique),old_overlaps=len(unique&previous),clean_unique=len(keep),indices=keep,calibrated=result))
    print(len(keep),result)
if __name__=='__main__':main()
