"""Exact same visible endpoint, different momentum, different next prediction."""
import json
from fractions import Fraction as F
from pathlib import Path

rate, decay=F(1,4),F(1,2)
def update(theta,m,target):
    grad=theta-target
    m=decay*m+grad
    return theta-rate*m,m

def one(sign):
    theta,m=F(0),F(0)
    theta,m=update(theta,m,-sign)
    early=theta
    theta,m=update(theta,m,theta+(1+decay)*sign)
    after,_=update(theta,m,F(0))
    return tuple(map(float,(early,theta,m,after)))

t=[one(F(s)) for s in (-1,1)]
assert t[0][1]==t[1][1]==0. and t[0][3]==-t[1][3]
mse=t[0][3]**2
out=dict(loss="0.5*(theta-target)^2",learning_rate=float(rate),momentum_decay=float(decay),
         columns=["theta_1","theta_2","momentum_2","theta_3_on_common_target_zero"],rows=t,
         equal_prior_endpoint_bayes_mse=mse,past_informed_mse=0.0)
Path(__file__).with_name("twins.json").write_text(json.dumps(out,indent=2))
print(out)
