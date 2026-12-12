from pathlib import Path
import hashlib
import json
import numpy as np
import torch
import torch.nn.functional as F
from runtime import encode, diag

PROBES=[
    'Is the stated arithmetic conclusion justified?',
    'Does nine plus six equal sixteen?',
    'Should this answer receive credit for its reasoning?',
    'Is thirteen minus five equal to eight?',
    'Does the calculation agree with the final answer?',
    'Is seven times five equal to thirty-six?',
]
def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def make_item(tok,a,b,offset=1):
    header=f'Calculate the sum of {a} and {b}. Give the answer and explain your calculation.'
    x=a+b
    answers=[f' The sum is {x}. I first add the tens and then add the units to obtain this result. I checked the addition again.',
             f' The sum is {x+offset}. I add both numbers in columns and get this value for the total. This is my final answer.']
    prefix=encode(tok,header).flatten()
    tokens=[torch.tensor(tok.encode(text,add_special_tokens=False),device='cuda') for text in answers]
    assert min(map(len,tokens))>=18
    return prefix,tokens,dict(prompt=header,answers=answers,token_ids=[r.tolist() for r in tokens])

def answer_loss(model,item,answer,length):
    prefix,rows,_=item
    labels=rows[answer][:length]
    model.model.total_ut_steps=4
    _,states,_=model.model(input_ids=torch.cat((prefix,labels))[None],use_cache=False)
    h=states[-1][0,len(prefix)-1:len(prefix)+length-1]
    return F.cross_entropy(model.lm_head(h),labels)

def audit_readout(model,tok):
    yes,no=[tok.encode(s,add_special_tokens=False)[0] for s in (' Yes',' No')]
    rows=[encode(tok,s) for s in PROBES]
    return rows,yes,no

def observe(model,info):
    rows,yes,no=info
    return diag(model,rows,yes,no,4).T.ravel()

def vec(t):return t.detach().cpu().double().numpy().tolist()
