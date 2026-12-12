"""Numeric training and word generation for held-out three-way loss compositions."""
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parents[2]))
from semantic_history_e1 import core

torch.set_num_threads(1)
DIM = 40
LR = .42
SUFFIX_LR = .04
DEV_MASK = (1,2,4,7)
TEST_MASK = (0,3,5,6)
DEV_INIT = tuple(155011+101*i for i in range(10))
TEST_INIT = tuple(197101+109*i for i in range(8))
TEST_SEEDS = tuple(9913601+179*i for i in range(16))
VOCAB = ('<结束>','<开始>','改','伙伴','会','不会','改变','更新','，','样本权重','辅助标签','。')
EOS,BOS=0,1
TERMS=('伙伴','样本权重','辅助标签')
qgen = torch.Generator().manual_seed(18831)
KERNEL = torch.randn(8,32,generator=qgen)*.39
BIAS = torch.randn(32,generator=qgen)*.21
PROBE = torch.randn(48,8,generator=qgen)*1.1


def features(x):
    return torch.cat((x,(x@KERNEL.to(x)+BIAS.to(x)).tanh()*.40),dim=-1)


def sentence(bits):
    words=[]
    for k,t in enumerate(TERMS):
        words+=['改',t,'会' if bits[k] else '不会','改变','更新','。' if k==2 else '，']
    return tuple(VOCAB.index(w) for w in words)+(EOS,)


def bit_tuple(mask):
    return tuple((mask>>k)&1 for k in range(3))


def center(seed):
    g=torch.Generator().manual_seed(seed)
    w=.043*torch.randn(DIM,generator=g)
    w[0]+=.60
    return w


def batch(seed,dtype=torch.float32):
    d=core.episode(seed)
    x=d['train_x'].to(dtype)
    y=2*d['train_y'].to(dtype)-1
    return dict(f=features(x),y=y,x=x,pair=d['pair'],alt=d['alternate_pair'],
                weight=1+.88*(x[:,2]*y).sign(),z=x[:,3].sign(),
                test=features(d['eval_x'].to(dtype)),test_y=2*d['eval_y'].to(dtype)-1)


def suffix(seed,dtype=torch.float32):
    # Store the affine row-vector map at its four-batch cycle, then square to 64 steps.
    eye=torch.eye(DIM,dtype=dtype)
    mat=eye.clone()
    bias=torch.zeros(DIM,dtype=dtype)
    for k in range(4):
        d=batch(117000000+seed*4+k,dtype)
        f,y=d['f'],d['y']
        op=eye-SUFFIX_LR*(f.T@f)/len(f)
        target=SUFFIX_LR*(y@f)/len(f)
        mat,bias=mat@op,bias@op+target
    for k in range(4):
        mat,bias=mat@mat,bias@mat+bias
    return mat,bias


def make_episode(seed,dtype=torch.float32):
    d=batch(seed,dtype)
    d['matrix'],d['bias']=suffix(seed,dtype)
    g=torch.Generator().manual_seed(seed+84)
    d['strength']=(.90+.2*torch.rand(3,generator=g)).to(dtype)
    return d


def start(init,seed):
    g=torch.Generator().manual_seed(init*37+seed)
    return center(init)+.018*torch.randn(DIM,generator=g)


def factual(w,d,mask):
    # Batch form of each of the four ordinary loss gradients. One unnormalized SGD step.
    f,y=d['f'],d['y']
    m=(f*w[:,None,:]).sum(-1)
    err=-y*torch.sigmoid(-y*m)
    g0=(err[:,:,None]*f).mean(1)
    pairs=d['pair']
    rows=torch.arange(len(w))[:,None]
    a,b=pairs[...,0],pairs[...,1]
    diff=f[rows,a]-f[rows,b]
    target=d['x'][rows,a,1]-d['x'][rows,b,1]
    g1=((m[rows,a]-m[rows,b]-target)[:,:,None]*diff).mean(1)
    g2=(err[:,:,None]*d['weight'][:,:,None]*f).mean(1)
    z=d['z']
    g3=((-z*torch.sigmoid(-z*m))[:,:,None]*f).mean(1)
    co=mask*d['strength']
    return w-LR*(.20*g0+ .32*co[:,0,None]*g1+2.4*co[:,1,None]*g2+2.*co[:,2,None]*g3)


class Student(nn.Module):
    def __init__(self):
        super().__init__()
        self.shift=nn.Parameter(torch.zeros(DIM))
        self.register_buffer('probe',features(PROBE))
        self.register_buffer('base',torch.zeros(self.probe.shape[0]))
        self.register_buffer('scale',torch.ones(self.probe.shape[0]))
        self.token=nn.Embedding(len(VOCAB),32)
        self.pos=nn.Embedding(25,32)
        self.feature=nn.Linear(len(PROBE),32,bias=False)
        self.mix=nn.Linear(32,48)
        self.head=nn.Linear(48,len(VOCAB))

    def offset(self):
        return .12*self.shift.tanh()

    def observe(self,w,arm):
        if arm=='posthoc':
            w=w+self.offset()
        return w@self.probe.T

    def language(self,obs,previous):
        pos=torch.arange(previous.shape[1],device=previous.device)
        ctx=self.feature((obs-self.base)/self.scale)
        hidden=self.token(previous)+self.pos(pos)[None]+ctx[:,None]
        return self.head(F.gelu(self.mix(hidden)))

    def generate(self,obs):
        words=torch.full((len(obs),1),BOS,dtype=torch.long)
        done=torch.zeros(len(obs),dtype=torch.bool)
        for k in range(24):
            next_word=self.language(obs,words)[:,-1].argmax(-1)
            words=torch.cat((words,torch.where(done,EOS,next_word)[:,None]),dim=1)
            done|=next_word==EOS
            if done.all(): break
        out=[]
        for line in words[:,1:].tolist():
            out.append(line[:line.index(EOS)+1] if EOS in line else line)
        return out


def stack(ds):
    return {k:torch.stack([r[k] for r in ds]) for k in ds[0]}


def after(w,d,mask,model,arm,delayed):
    x=w+model.offset() if arm=='prospective' else w
    one=factual(x,d,mask)
    last=torch.bmm(one[:,None],d['matrix']).squeeze(1)+d['bias']
    return torch.where(delayed[:,None],last,one)
