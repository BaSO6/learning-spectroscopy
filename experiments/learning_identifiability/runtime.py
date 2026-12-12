"""Ouro FP32 forward and readout. Right padding cannot affect earlier causal positions."""
import os
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_PATH = os.environ['OURO_BASE']
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

def initialise():
    torch.manual_seed(20261210)
    tok = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, torch_dtype=torch.float32, trust_remote_code=True,
                                                  local_files_only=True).cuda().eval()
    model.requires_grad_(False)
    active = {}
    for i in (20, 21, 22, 23):
        layer = model.model.layers[i]
        for name, mod in [('q', layer.self_attn.q_proj), ('o', layer.self_attn.o_proj), ('down', layer.mlp.down_proj)]:
            active[f'{i}.{name}'] = mod.weight.requires_grad_(True)
    return model, tok, active

def hidden(model, rows, depth, width=None):
    rows = [r.flatten() for r in rows]
    lengths = [len(r) for r in rows]
    width = max(lengths + [width or 0])
    batch = torch.stack([F.pad(r, (0, width-len(r)), value=0) for r in rows])
    model.model.total_ut_steps = depth
    _, states, _ = model.model(input_ids=batch, use_cache=False)
    ix = torch.arange(len(rows), device=batch.device)
    pos = torch.tensor(lengths, device=batch.device)-1
    return torch.stack([s[ix, pos] for s in states])

def diag(model, rows, yes, no, depth):
    with torch.no_grad():
        hs = hidden(model, rows, depth)
        scores = F.linear(hs, model.lm_head.weight[[yes,no]])
        return (scores[...,0]-scores[...,1]).cpu().double().numpy()

def encode(tok, text):
    return tok(text, return_tensors='pt').input_ids.cuda()

def write_json(path, value):
    path = Path(path)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
    tmp.replace(path)

def ckpt(params):
    return [p.detach().clone() for p in params]

@torch.no_grad()
def reset(params, values):
    for p, v in zip(params, values):
        p.copy_(v)
