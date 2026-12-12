import sys
from policy import Policy
from protocol import DATA,load,sha
from trajectory import run_predictions

if __name__=='__main__':
    arm,ep=sys.argv[1],int(sys.argv[2])
    src=DATA/'frozen'/f'{arm}.json'
    assert sha(src)==load(DATA/'laws_frozen.json')[arm]
    law=load(src)
    p=Policy(arm)
    assert p.start_hash==law['start']
    run_predictions(p,arm,ep,law)
