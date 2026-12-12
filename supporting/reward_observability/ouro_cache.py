"""Cache exact native token log probabilities and last-layer input for a six-row adapter."""
from pathlib import Path
import sys,os
import numpy as np
import torch
from transformers import AutoTokenizer,AutoModelForCausalLM
from tasks import make,wording,save
ROOT=Path('Z'); ROOT.mkdir(exist_ok=True)
BASE=os.environ.get('FISH_OURO_MODEL','/personal_fast_storage/research/loop_reverse_eng/models/Ouro-1.4B')
def main():
    tok=AutoTokenizer.from_pretrained(BASE,trust_remote_code=True)
    words=[' X',' Y',' A',' B',' C',' D']
    tokens=[tok.encode(w,add_special_tokens=False) for w in words]
    assert all(len(t)==1 for t in tokens),tokens
    ids=[t[0] for t in tokens];save(ROOT/'labels.json',ids)
    net=AutoModelForCausalLM.from_pretrained(BASE,torch_dtype=torch.bfloat16,trust_remote_code=True,attn_implementation='sdpa',device_map='cuda').eval()
    net.requires_grad_(False)
    proj=None
    with torch.inference_mode():
        for split,n,seed in [('train',640,2915),('dev',112,4029),('anchor',64,5931),('far',160,7531)]:
            if len(sys.argv)>1 and split not in sys.argv[1:]:continue
            rows=make(seed,n,split);save(ROOT/(split+'.json'),rows);out=[]
            for start in range(0,n,4):
                items=rows[start:start+4]; seq=[];pos=[]
                for q in items:
                    prompt=wording(q); prefix=tok.encode(prompt,add_special_tokens=False);pos.append(len(prefix)-1)
                    assert tok.encode(prompt+' X A B',add_special_tokens=False)==prefix+[ids[i] for i in (0,2,3)]
                    for a in ids[:2]:
                        for m in ids[2:]:seq.append(torch.tensor(prefix+[a,m]))
                lengths=torch.tensor([len(s) for s in seq],device='cuda')
                batch=torch.nn.utils.rnn.pad_sequence(seq,batch_first=True,padding_value=0).cuda()
                mask=(torch.arange(batch.shape[1],device='cuda')[None,:]<lengths[:,None]).long()
                _,hs,_=net.model(input_ids=batch,attention_mask=mask,use_cache=False)
                num=len(items);seqidx=torch.arange(num,device='cuda')[:,None]*8+torch.tensor([0,0,4,*range(8)],device='cuda')[None,:]
                slot=torch.tensor(pos,device='cuda')[:,None]+torch.tensor([0,1,1,*([2]*8)],device='cuda')[None,:]
                h=torch.stack([v[seqidx,slot] for v in hs],1)
                if proj is None:
                    proj=torch.randn(h.shape[-1],256,generator=torch.Generator().manual_seed(1229))/h.shape[-1]**.5
                    torch.save(proj,ROOT/'projection.pt')
                projected=h.float()@proj.to(h.device)
                native=net.lm_head(h).float().log_softmax(-1)
                lp=native[...,ids];native[...,ids]=-torch.inf
                oth=native.logsumexp(-1,keepdim=True); best,ind=native.topk(5)
                out.append([x.cpu().numpy() for x in (projected,lp,oth,best,ind)])
                if start%128==0:print(split,start,flush=True)
            np.savez(ROOT/(split+'_cache.npz'),**dict(zip(('h','lp','other','best','ix'),(np.concatenate(a) for a in zip(*out)))))
if __name__=='__main__':main()
