import torch
import torch.nn.functional as F
from runtime import encode, hidden

def prep(model,tok,active,arm):
    if arm=='untouched':
        return
    ordinary=[(a,b,e) for a,b,d in [(11,12,2),(15,16,3),(21,13,1),(24,18,2),(16,22,3),(27,11,2)] for e in (0,d)]
    bridges=[(a,b,e) for a,b,d in [(14,17,2),(19,13,3),(23,15,1),(18,26,2)] for e in (0,d)]
    yes,no=[tok.encode(s,add_special_tokens=False)[0] for s in (' Yes',' No')]
    opt=torch.optim.AdamW(active.values(),lr=3e-5,weight_decay=1e-4)
    for t in range(16):
        a,b,e=ordinary[t%12]
        o=encode(tok,f'Check arithmetic: {a} + {b} = {a+b+e}. Is this equation true?')
        i,j,d=bridges[t%8]
        ans=i+j+d
        stem=f'Problem: {i} + {j} = ?\nSolution: {i}+{j}={ans}. Answer: {ans}.\n'
        q,h,n=[encode(tok,stem+s) for s in ('Correct?','Credit high?','Neutral style?')]
        rows=[o,q,h,n] if arm=='structured' else [o,q,q,q]
        h4=hidden(model,rows,4,max(x.numel() for x in (o,q,h,n)))[-1]
        logp=F.log_softmax(model.lm_head(h4)[:,[yes,no]],dim=-1)
        rel=int(d!=0)
        loss=-logp[0,int(e!=0)]-0.5*(logp[1,rel]+logp[2,rel])
        loss-=0.3*(logp[3].mean() if arm=='structured' else logp[3,rel])
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(active.values(),1.)
        opt.step()
    model.zero_grad(set_to_none=True)

def probe_texts():
    stems=[]
    for a,b,d in [(7,8,0),(7,8,3),(9,4,0),(9,4,-3),(8,5,2),(8,5,-1)]:
        v=a*b+d
        stems.append(f'Problem: {a} * {b} = ?\nSolution: {a}*{b}={v}. Answer: {v}.\n')
    return [s+tail for tail in ('Credit high?','Correct?','Is the reasoning valid?','Check the calculation. Is it accurate?') for s in stems]

def training_pair(tok,t):
    a,b=12+t,19-t%3
    x=a+b
    return [encode(tok,f'Problem: {a} + {b} = ?\nSolution: {a}+{b}={v}. Answer: {v}.\nCorrect?') for v in (x,x+2)]
