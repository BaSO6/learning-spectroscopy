"""Bounds on observable distribution change over answer labels plus OTHER."""
import math

def intervals(listed, cap, residual):
    """listed has one entry per candidate answer, None when censored. No renormalization."""
    if not (0<=cap<=1 and 0<=residual<=1):
        raise ValueError("Invalid reported tail cap or residual")
    if any(x is not None and (not math.isfinite(x) or x<0 or x>1) for x in listed):
        raise ValueError("Invalid observed probability")
    if sum(x for x in listed if x is not None)>1.000001:
        raise ValueError("Observed mass exceeds one")
    upper_missing=min(cap,residual)
    out=[(0.,upper_missing) if p is None else (p,p) for p in listed]
    out.append((max(0.,1-sum(b for _,b in out)), max(0.,1-sum(a for a,_ in out))))
    return out


def total_variation(first,second):
    """Conservative interval for TV after coarsening the vocabulary to the same categories."""
    if len(first)!=len(second):
        raise ValueError("Candidate sets differ")
    lo=sum(max(0.,a-d,c-b) for (a,b),(c,d) in zip(first,second))*.5
    hi=sum(max(b-c,d-a) for (a,b),(c,d) in zip(first,second))*.5
    return max(0.,min(lo,1.)),max(0.,min(hi,1.))
