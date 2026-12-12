"""Independent whole-suffix validation of a local K/V-to-vocabulary transport on Ouro."""
import copy,json,sys
from pathlib import Path
import numpy as np
import torch
from ouro_check import HERE,BASE,CKPTS,SimpleUTCache,AutoModelForCausalLM,PeftModel,AutoTokenizer,fixtures

def cache_copy(prefix,k,v):
    c=SimpleUTCache(96); c.key_cache=prefix.key_cache.copy();c.value_cache=prefix.value_cache.copy()
    c.key_cache[-1]=k;c.value_cache[-1]=v
    return c

def run_case(raw,ids,q,alpha_list,beta,audit=False):
    n=ids.size(1); layer=raw.model.layers[-1]; att=layer.self_attn
    orig=SimpleUTCache(96)
    with torch.no_grad():
        raw.model(input_ids=ids,past_key_values=orig,use_cache=True)
        keep={}
        def capture(module,args,kwargs):
            if kwargs['current_ut']==3:keep['res']=args[0][:,-1:].detach()
        def capture_att(module,args,kwargs):
            if kwargs['current_ut']==3:
                keep['h']=kwargs['hidden_states'][:,-1:].detach()
                keep['pos']=tuple(x[:,-1:] for x in kwargs['position_embeddings'])
        hooks=[layer.register_forward_pre_hook(capture,with_kwargs=True),att.register_forward_pre_hook(capture_att,with_kwargs=True)]
        c=cache_copy(orig,orig.key_cache[-1],orig.value_cache[-1])
        _,hs,_=raw.model(input_ids=q,past_key_values=c,use_cache=True)
        for h in hooks:h.remove()
        native=raw.lm_head(hs[-1][:,-1])
        combined_k,combined_v=c.key_cache[-1],c.value_cache[-1]
        mk=torch.stack(orig.key_cache[23::24]).mean(0);mv=torch.stack(orig.value_cache[23::24]).mean(0)
        k0=orig.key_cache[-1];v0=orig.value_cache[-1]
        rotate=sys.modules[att.__class__.__module__].apply_rotary_pos_emb
        proj=att.q_proj(keep['h']).view(len(ids),1,-1,att.head_dim).transpose(1,2)
        query=rotate(proj,proj,*keep['pos'])[0]
        def weights(k):return (query@k.transpose(-1,-2)*att.scaling).softmax(-1)
        a0=weights(combined_k);head=a0@combined_v
    def down(heads):
        z=keep['res']+layer.input_layernorm_2(att.o_proj(heads.transpose(1,2).reshape(len(ids),1,-1)))
        z=z+layer.post_attention_layernorm_2(layer.mlp(layer.post_attention_layernorm(z)))
        return raw.lm_head(raw.model.norm(z)[:,0])
    z0=down(head)
    records=[];checks=[]
    for alpha in alpha_list:
        k1=k0+alpha*(mk-k0);v1=v0+alpha*(mv-v0)
        a1=weights(torch.cat((k1,combined_k[:,:,n:]),2)); all_v=torch.cat((v1,combined_v[:,:,n:]),2)
        dk=(a1-a0)@combined_v;dv=a0@(all_v-combined_v);cross=(a1-a0)@(all_v-combined_v)
        direct=dk+dv+cross;truth=down(head+direct)
        deriv=lambda u:torch.func.jvp(down,(head,),(u,))[1]
        jd=deriv(direct); jl=deriv(dk+dv)
        row=torch.stack([z0,down(head+dk)+down(head+dv)-z0,z0+jd,z0+jl,z0+beta*jd,truth])
        if audit:
            # Hold the suffix history fixed except for the final layer's prefix. All suffix queries at
            # this last layer read the patched prefix; same-layer projections are computed before attention.
            c=cache_copy(orig,k1,v1);_,ht,_=raw.model(input_ids=q,past_key_values=c,use_cache=True)
            alt=raw.lm_head(ht[-1][:,-1]);err=(truth-alt).abs().max().item()
        else:err=None
        checks.append(dict(head=float((head+direct-a1@all_v).abs().max()),baseline=float((z0-native).abs().max()),
                           intervention=err,term_rms=[float(x.square().mean().sqrt()) for x in (dk,dv,cross,direct)]))
        records.append(row.detach().cpu().numpy())
    return records,checks

def main():
    beta=json.loads((HERE/'predictions/seal.json').read_text())['coefficient']
    tok=AutoTokenizer.from_pretrained(BASE,trust_remote_code=True);rows=fixtures(tok)
    base=AutoModelForCausalLM.from_pretrained(BASE,trust_remote_code=True,torch_dtype=torch.float32,
                                            attn_implementation='eager',device_map='cuda').eval()
    torch.set_float32_matmul_precision('highest');base.requires_grad_(False)
    model=None;out=HERE/'ouro_terminal';out.mkdir(exist_ok=True)
    for seed in (303,404,505):
        for recipe in ('full','mean_kv'):
            name=f'plain_matched__{recipe}__s{seed}'
            if model is None:model=PeftModel.from_pretrained(base,CKPTS/name,adapter_name=name)
            else:model.load_adapter(str(CKPTS/name),adapter_name=name)
            model.set_adapter(name);model.eval();model.requires_grad_(False);raw=model.base_model.model
            allrows=[]; checks=[];golds=[]
            for i in (0,2,4,6,8,10):
                row=rows[i]; ids=torch.tensor(row['prefix'],device='cuda');q=torch.tensor([row['q']]*2,device='cuda')
                z,qa=run_case(raw,ids,q,(.35,.75),beta,audit=i in (0,6))
                allrows.append(z);checks.extend(qa);golds.append(row['answers'])
            zs=np.array(allrows)
            # Stable full-vocabulary softmax and response errors before packing doubles to summaries.
            prob=np.exp(zs-zs.max(-1,keepdims=True),dtype=np.float64);prob/=prob.sum(-1,keepdims=True)
            truth=prob[:,:,5:6]; e=np.abs(prob[:,:,:5]-truth).sum(-1)/2
            label=np.broadcast_to(np.array(golds)[:,None,None,:,None],prob.shape[:-1]+(1,))
            pg=np.take_along_axis(prob,label,-1)[...,0]
            edit=zs[:,:,:,1]-zs[:,:,:,0]; edit-=edit.mean(-1,keepdims=True)
            rms=np.mean((edit[:,:,:5]-edit[:,:,5:6])**2,-1)**.5
            file=out/(name+'.npz');np.savez_compressed(file,tv=e,correct=pg,edit_rmse=rms,items=[0,2,4,6,8,10])
            (out/(name+'.json')).write_text(json.dumps(checks))
            print(name, np.round(e.mean((0,1,3)),6),flush=True)
if __name__=='__main__':main()
