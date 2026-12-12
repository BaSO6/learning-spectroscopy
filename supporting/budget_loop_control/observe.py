"""Generate only the 1,920 fixed inputs per checkpoint and expose two API views."""
import hashlib
import importlib.util
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
import secrets
import numpy as np
import torch
HERE=Path(__file__).resolve().parent
OBS=Path(os.environ['CHANNEL_AUDIT'])
MODELS=Path(os.environ['CACHE_LAB'])
def module(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    return mod
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def save(path,data):path.write_text(json.dumps(data,indent=2))
def main():
    torch.set_num_threads(1);torch.set_float32_matmul_precision('high')
    fixture=module(OBS/'observe.py','source_fixtures').fixture
    models=module(MODELS/'model.py','source_cache_model')
    assert models.ROUNDS==3
    items=json.loads((HERE/'query_plan.json').read_text())
    original=json.loads((OBS/'fixture_hashes.json').read_text())
    cells=defaultdict(list)
    for ix,row in enumerate(items):cells[(row['split'],row['n'],row['d'],row['cell'])].append((ix,row['source']))
    assert len(cells)==70 and len(items)==320
    inputs={};selected_digests=[]; rows_seen=set()
    for (sp,n,d,idx),indices in cells.items():
        x,_=fixture(n,d)
        record=original[idx];assert (record['split'],record['n'],record['d'])==(sp,n,d)
        assert hashlib.sha256(x.astype('<i8').tobytes()).hexdigest()==record['sha256_x']
        panel=x.reshape(2,3,48,n+2,4)
        ar=np.stack([panel[:,:,source,:,:] for _,source in indices])
        seq=ar.reshape(-1,n+2,4)
        inputs[idx]=torch.from_numpy(seq).cuda()
        selected_digests.append(dict(split=sp,n=n,d=d,indices=[s for _,s in indices],input_shape=list(seq.shape),sha256=hashlib.sha256(seq.astype('<i8').tobytes()).hexdigest()))
        rows_seen.update(i for i,_ in indices)
    assert rows_seen==set(range(320)) and sum(x.shape[0] for x in inputs.values())==1920
    save(HERE/'fixture_manifest.json',selected_digests)
    dest=HERE/'observations';dest.mkdir(exist_ok=False)
    key={}; metadata=[]
    for seed in (2201,2202):
        path=MODELS/'results'/'runs'/f's{seed}_mean_round.pt'
        ck=torch.load(path,weights_only=False,map_location='cpu')
        assert ck['seed']==seed and ck['mechanism']=='mean_round'
        net=models.MemoryModel(ck['mechanism']).to('cuda').eval()
        net.load_state_dict(ck['model'],strict=True)
        eid=secrets.token_hex(6);key[eid]=dict(seed=seed,mode=ck['mechanism'],file=path.name,sha256=digest(path))
        ids_all=np.zeros((320,2,3,5),dtype='uint8')
        mass_all=np.zeros((320,2,3,5),dtype='float32')
        greedy_all=np.zeros((320,2,3),dtype='uint8');count=0
        cache_probe=[]
        with torch.inference_mode():
            for (sp,n,d,idx),positions in cells.items():
                x=inputs[idx]
                if not cache_probe:
                    original_read=net.core.read
                    def watch(q,k,v,qpos):
                        cache_probe.append({'query_positions':q.shape[2],'key_positions':k.shape[2],'value_positions':v.shape[2]})
                        return original_read(q,k,v,qpos)
                    net.core.read=watch
                probs=net(x).float().softmax(-1).cpu().numpy().reshape(len(positions),2,3,16)
                if 'read' in vars(net.core):del net.core.read
                assert np.allclose(probs.sum(-1),1,atol=1e-6)
                count+=x.shape[0]
                top=np.argsort(-probs,axis=-1,kind='stable')[...,:5]
                ix=[i for i,_ in positions]
                ids_all[ix]=top;mass_all[ix]=np.take_along_axis(probs,top,axis=-1)
                greedy_all[ix]=probs.argmax(-1)
        assert np.array_equal(ids_all[...,0],greedy_all) and count==1920
        assert [(t['query_positions'],t['key_positions'],t['value_positions']) for t in cache_probe]==[(39,39,39)]*3+[(1,40,40)]*3
        np.savez_compressed(dest/f'{eid}-top5.npz',ids=ids_all,probability=mass_all)
        np.savez_compressed(dest/f'{eid}-greedy.npz',token=greedy_all)
        metadata.append({'id':eid,'forward_examples':count,'fit':1200,'confirm':720,'round_axis_full_positions_first_in_budget_forward':cache_probe})
    save(HERE/'sealed_key.json',key)
    save(HERE/'observing_audit.json',{'query_plan_sha256':digest(HERE/'query_plan.json'),
                'model_sha256':digest(MODELS/'model.py'),'fixture_generator_sha256':digest(OBS/'observe.py'),
                'pytorch':torch.__version__,'device':torch.cuda.get_device_name(0),'endpoints':metadata})
if __name__=='__main__':main()
