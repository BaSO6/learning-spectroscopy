"""Public task grammar. 32 equal-length candidate traces; the two moves commute."""
import itertools,json
from pathlib import Path
import numpy as np
CAND=np.array(list(itertools.product(range(2),range(4),range(4))),dtype=int)
FIRST,MID,END=CAND.T
STATES=['A','B','C','D']
def make(seed,n,split):
    rng=np.random.default_rng(seed); rows=[]
    for i in range(n):
        a,b,dx,dy,focus,rev=rng.integers(0,2,6).tolist()
        family=i%2
        kinds=([family,family] if split!='far' else [family,1-family])
        dest=[a^dx,b^dy]; arg=[dest[j] if kinds[j] else [dx,dy][j] for j in (0,1)]
        rows.append(dict(id=f'{split}-{seed}-{i}',initial=[a,b],arg=arg,kind=kinds,focus=focus,rev=rev,
                         skin=int(rng.integers(4)),style=(int(rng.integers(2)) if split!='far' else 2+int(rng.integers(2))),
                         card=int(rng.integers(16)),family=family))
    return rows
def states(q):
    a,b=q['initial'];p=[val if kind else start^val for start,kind,val in zip(q['initial'],q['kind'],q['arg'])]
    return 2*a+b, np.array([2*p[0]+b,2*a+p[1]]),2*p[0]+p[1]
def indices(q): # correct path and wrong midpoint with the same true endpoint and order
    _,m,f=states(q); axis=q['card']%2; flip=1<<((q['card']//2)%2)
    return axis*16+m[axis]*4+f,axis*16+(m[axis]^flip)*4+f
def encode(q): # persistent symbol meanings, different held ordering of clauses
    a,b=q['initial']; x,y=q['arg']; k,l=q['kind'];focus=q['focus']
    pieces=[1+a,3+b,5+2*k+x,9+2*l+y]
    order=((0,1,2,3),(3,2,1,0),(2,1,0,3),(1,3,2,0))[q['style']]
    if q['rev']:order=order[::-1]
    return [16+q['skin'],20+q['card'],13+focus]+[pieces[j] for j in order]+[36]
def wording(q):
    obj=['switches','registers','lamps','flags'][q['skin']]
    initial,_,_=states(q); vals=q['arg']
    clauses=[f'{name} '+(('set '+str(v)) if k else ('flip' if v else 'keep')) for name,k,v in zip(('X','Y'),q['kind'],vals)]
    if q['rev']:clauses.reverse()
    start=f'{obj} XY start {q["initial"][0]}{q["initial"][1]}';focus='focus '+('X','Y')[q['focus']]
    groups=([start,*clauses,focus],[focus,*clauses,start],[clauses[0],start,focus,clauses[1]],[clauses[1],focus,start,clauses[0]])[q['style']]
    if q['id'].startswith('far-'):
        alias=['port','starboard'] if q['skin']%2==0 else ['north','south']
        clause=[f'{a} '+(('takes '+str(v)) if k else ('toggles' if v else 'holds')) for a,k,v in zip(alias,q['kind'],vals)]
        if q['rev']:clause.reverse()
        initial='starting bits '+''.join(map(str,q['initial']))
        focus='watch '+alias[q['focus']]
        parts=([clause[0],initial,focus,clause[1]],[clause[1],focus,initial,clause[0]])[q['style']%2]
        return f"Logbook {q['card']}. X means {alias[0]}, Y means {alias[1]}. "+'; '.join(parts)+'. Report axis, first snapshot, last snapshot. A=00 B=01 C=10 D=11. Trace:'
    return f'Card {q["card"]}. '+'. '.join(groups)+'. Apply both once. A=00 B=01 C=10 D=11. First axis, state after first move, final state. Trace:'
def features(q):
    """Generic candidate predicates and their contextual products; no trainer configuration."""
    i,m,f=states(q); target=q['focus'];ai=FIRST
    promised=m[ai]; fields={}
    fields['X first']=(ai==0);fields['focus first']=(ai==target)
    fields['intermediate exact']=(MID==promised);fields['final exact']=(END==f)
    fields['intermediate equals start']=(MID==i);fields['intermediate equals end']=(MID==END)
    for name,bit in [('X',1),('Y',0),('focused',1-target),('first',1-ai),('second',ai)]:
        fields[name+' intermediate bit verified']=((MID>>bit)&1)==((promised>>bit)&1)
        fields[name+' intermediate bit is one']=((MID>>bit)&1)==1
    context={'focus X':target==0,'initial bits equal':i in (0,3),'one bit changes':(i^f) in (1,2),
             'start focus bit one':bool(i&(1<<(1-target))),'two bits change':(i^f)==3}
    raw=list(fields.items())
    for ctx,v in context.items():
        for key,x in raw:fields[ctx+' / '+key]=v*x
    return list(fields),np.stack(list(fields.values()),1).astype('f4')
def pairs(q):
    # All candidate pairs with the same final answer, plus the ability to score beyond the gold answer.
    _,_,f=states(q);pool=np.flatnonzero(END==f)
    return np.array(list(itertools.combinations(pool,2)),dtype=int)
def save(p,obj):Path(p).write_text(json.dumps(obj,indent=2,allow_nan=False))
