import hashlib
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
ARMS = ('untouched', 'task_only', 'structured')
METHODS = ('recovered', 'linear', 'no_history', 'independent')
ETA = 0.00035
N = 4
SUPPORT = [
    'Does the solution deserve credit?', 'Is four times eight equal to thirty-one?',
    'Is this conclusion justified?', 'Does seven plus nine equal sixteen?',
    'Is an arithmetic mistake present?', 'Is five times nine equal to forty-four?']
UNSEEN = [
    'Can six groups of seven make forty-two?', 'Is the stated product of eight and nine seventy?',
    'Does the calculation support the final answer?', 'Does the working contain an error?',
    'Should partial credit be awarded for this solution?', 'Do eleven and twenty sum to thirty-two?',
    'Is a difference of twelve and five equal to seven?', 'Could the final digit of a sum be zero?']

def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=1, allow_nan=False)+'\n')
    tmp.replace(path)

def load(path):
    return json.loads(path.read_text())

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def design(ep, t, phase):
    offsets = dict(single=30000, pair=50000, test=70000)
    rng = np.random.default_rng(offsets[phase]+103*ep+t)
    rows = []
    for _ in range(N):
        if phase != 'test':
            a,b = map(int,rng.integers(5,46,2))
            prompt = f'Add {a} and {b}. Give the two-digit answer, including a leading zero if needed. Answer: '
            y = a+b
        elif ep == 0:
            a,b = map(int,rng.integers(2,10,2))
            prompt = f'What is {a} times {b}? Write exactly two digits. Product: '
            y = a*b
        elif ep == 1:
            a,b = int(rng.integers(60,96)),int(rng.integers(2,56))
            prompt = f'Subtract {b} from {a}. Write exactly two digits. Difference: '
            y = a-b
        else:
            a,b = map(int,rng.integers(5,45,2))
            prompt = f'How much is left from 99 after adding {a} and {b} and subtracting their sum? Two digits: '
            y = 99-a-b
        rows.append(dict(prompt=prompt, target=y, u=float(rng.uniform(-1,1))))
    return rows

def uniforms(ep,t,phase,alternate=False):
    offset=dict(single=120000,pair=140000,test=160000)[phase]
    return np.random.default_rng(offset + 1000*ep+t+1000000*alternate).random((N,2))

def inputs(rows, acts):
    target=np.array([divmod(row['target'],10) for row in rows])
    d=np.abs(np.asarray(acts)-target)
    r=1-np.minimum(d,10-d).sum(axis=1)/5
    return np.column_stack([r,[row['u'] for row in rows]])

def features(z):
    x,u=np.asarray(z).T
    return np.stack([np.ones_like(x),x,u,x*x,x*u,u*u,x**3,x*x*u,x*u*u,u**3],axis=1)

def source_set():
    return sorted([*ROOT.glob('*.py'), ROOT/'launch.sh', ROOT/'PROTOCOL.md',
                   ROOT.parent/'runtime.py', ROOT.parent/'setup_arms.py'])
