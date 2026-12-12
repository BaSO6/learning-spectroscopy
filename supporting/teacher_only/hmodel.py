import copy,math
import torch
from torch import nn
import torch.nn.functional as F
WIDTH,HEADS,R,VOCAB=40,4,4,48
AX=[37,38]; ST=[39,40,41,42]
class Block(nn.Module):
    def __init__(self):
        super().__init__();self.norm=nn.LayerNorm(WIDTH);self.qkv=nn.Linear(WIDTH,3*WIDTH);self.out=nn.Linear(WIDTH,WIDTH)
        self.ff=nn.Sequential(nn.LayerNorm(WIDTH),nn.Linear(WIDTH,2*WIDTH),nn.GELU(),nn.Linear(2*WIDTH,WIDTH))
    def forward(self,h):
        b,n,_=h.shape;q,k,v=self.qkv(self.norm(h)).reshape(b,n,3,HEADS,-1).permute(2,0,3,1,4)
        a=F.scaled_dot_product_attention(q,k,v,is_causal=True)
        h=h+self.out(a.transpose(1,2).reshape(b,n,WIDTH));return h+self.ff(h)
class Model(nn.Module):
    def __init__(self,shared):
        super().__init__();self.emb=nn.Embedding(VOCAB,WIDTH);self.pos=nn.Parameter(torch.randn(10,WIDTH)*.04)
        core=Block();self.layers=nn.ModuleList([core] if shared else [copy.deepcopy(core) for _ in range(R)])
        self.head=nn.Sequential(nn.LayerNorm(WIDTH),nn.Linear(WIDTH,VOCAB))
    def forward(self,ids,all_depth=False):
        h=self.emb(ids)+self.pos[:ids.shape[1]];z=[]
        for r in range(R):
            h=self.layers[r%len(self.layers)](h)
            if all_depth or r==R-1:z.append(self.head(h[:,-3:]))
        return torch.stack(z,1)
def expand(net):
    other=Model(False).to(next(net.parameters()).device)
    other.emb.load_state_dict(net.emb.state_dict());other.head.load_state_dict(net.head.state_dict());other.pos.data.copy_(net.pos)
    for layer in other.layers:layer.load_state_dict(net.layers[0].state_dict())
    return other
def tree(net,q,all_depth):
    b=len(q);device=q.device
    axis=torch.tensor(AX,device=device).repeat_interleave(4)
    mid=torch.tensor(ST,device=device).repeat(2)
    ix=torch.cat((q[:,None,:].expand(-1,8,-1),axis[None,:,None].expand(b,-1,-1),mid[None,:,None].expand(b,-1,-1)),2)
    z=net(ix.reshape(b*8,-1),all_depth).reshape(b,2,4,-1,3,VOCAB)
    return torch.cat((z[:,0,0,:,0,None,:],z[:,:,0,:,1].transpose(1,2),z[:,:,:,:,2].reshape(b,8,-1,VOCAB).transpose(1,2)),2)
def seqlog(t):
    lp=t.log_softmax(-1)
    a=lp[:,:,0,AX];m=lp[:,:,1:3,ST];f=lp[:,:,3:,ST]
    return (a[:,:,:,None,None]+m[:,:,:,:,None]+f.reshape(*a.shape,4,4)).flatten(2)
