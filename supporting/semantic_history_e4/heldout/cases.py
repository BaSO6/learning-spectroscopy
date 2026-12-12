"""Private until prediction seal. Designed following both frozen observer receipts."""
import torch
from torch.nn import functional as F
import shared

EPISODES=tuple(8712407+337*i for i in range(12))
LAWS={name:{'equiv_copy':name=='centered_constant'} for name in
      ('margin_transport','centered','centered_constant','hybrid','hybrid_graph')}
EQUIVALENTS=('centered','centered_constant')
TWINS=('hybrid','hybrid_graph')
QUERIES={
    'identity':('familiar',(0.,0.,0.),'Apply the identity transformation.'),
    'full_repair':('familiar',(1.,0.,0.),'Reassign every eligible partner within class.'),
    'class_reweight':('familiar',(0.,-.6,0.),'Use class-one weight 0.4 and class-zero weight 1.6.'),
    'nuisance_rescale':('familiar',(0.,0.,.5),'Multiply the second input coordinate by 1.5.'),
    'fractional_triple':('novel_combination',(.375,.35,-.25),'Rewire the first three eligible blocks, increase class-one weight by 0.35 and reduce class-zero weight by 0.35, and multiply the second input coordinate by 0.75.'),
    'corner_triple':('novel_combination',(1.,-.6,.5),'Apply full rewiring, class-one weight 0.4 and class-zero weight 1.6, and second-coordinate scaling by 1.5.'),
    'signal_reflection':('new_primitive',None,'Reflect the first input coordinate about zero while retaining the labels, all weights and all partners.'),
    'alternating_labels':('new_primitive',None,'Complement each binary label whose zero-based sample index modulo 8 is 0, 1, 2, or 3; retain the original features, partners and sample weights.'),
}


def transform(name,b):
    split,d,_=QUERIES[name]
    if d is not None:
        return shared.intervene(b,d)
    out={k:v.clone() for k,v in b.items()}
    if name=='signal_reflection':
        out['x'][:,0].neg_()
    elif name=='alternating_labels':
        mask=torch.arange(len(out['y'])) % 8 < 4
        out['y'][mask]=1-out['y'][mask]
    else:
        raise ValueError(name)
    return out


def adjacency(b):
    n=len(b['x'])
    out=b['x'].new_zeros((n,n))
    i,j=b['pairs'].unbind(-1)
    out[i,j]=1
    return out


def objective(name,original_batch):
    """The same function object handles factual and counterfactual data at the same start."""
    frozen_edges=adjacency(original_batch)
    def loss(theta,b):
        logits,h=shared.numeric(theta,b['x'])
        y,w=b['y'],b['weight']
        ce=(w*F.cross_entropy(logits,y,reduction='none')).mean()
        prob=logits.softmax(-1)[:,1]
        brier=(w*(prob-y).square()).mean()
        if name=='margin_transport':
            margin=logits[:,1]-logits[:,0]
            i,j=b['pairs'].unbind(-1)
            penalty=((1+(margin[i]-margin[j]).square()).sqrt()-1)
            return .7*ce+.3*brier+.52*((w[i]+w[j])*.5*penalty).mean()
        if name in ('centered','centered_constant'):
            center=(w[:,None]*h).sum(0)/w.sum()
            loss=.85*ce+.15*brier+.38*(w*(h-center).square().sum(-1)).mean()
            return loss+(.071*b['x'].square().mean()+.026*b['y'].float().mean()) if name=='centered_constant' else loss
        if name in ('hybrid','hybrid_graph'):
            base=.7*ce+.3*brier+.16*(w*h.square().sum(-1)).mean()
            if name=='hybrid':
                return base
            w_pair=(w[:,None]+w[None,:])*.5
            contrast=((adjacency(b)-frozen_edges)*w_pair*(h@h.T)).sum()/len(b['pairs'])
            return base+1.75*contrast
        raise ValueError(name)
    return loss
