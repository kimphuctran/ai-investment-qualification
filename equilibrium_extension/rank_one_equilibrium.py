"""Bounded rank-one quadratic equilibrium with both lower and upper bounds.

Minimise .5*delta*e'e + .5*q*(sum(e))**2 - h'e, 0 <= e <= caps.
The sorted breakpoint sweep takes O(N log N) operations and O(N) storage.
It is a general reference implementation; frozen EU27 results retain their
vectorised, lower-bound-only fast path on its explicitly checked domain.
"""
from __future__ import annotations
import math
import numpy as np


def solve_rank_one(h, caps, delta, q):
    h=np.asarray(h,dtype=float)
    caps=np.asarray(caps,dtype=float)
    if h.ndim!=1 or caps.shape!=h.shape or not len(h):
        raise ValueError('h and caps must be nonempty vectors of equal shape')
    if not np.all(np.isfinite(h)) or not np.all(np.isfinite(caps)):
        raise ValueError('Inputs must be finite')
    if np.any(caps<0) or not np.isfinite(delta) or delta<=0 or not np.isfinite(q) or q<0:
        raise ValueError('Require caps >= 0, delta > 0, q >= 0')
    if q==0:
        return np.clip(h/delta,0,caps)
    total_cap=float(math.fsum(caps))
    if total_cap==0:
        return np.zeros_like(h)
    # Membership immediately to the right of S=0. Zero breakpoints are already
    # processed by using strict inequalities for the upper-bound set.
    positive=caps>0
    upper=positive & (h>delta*caps)
    free=positive & (h>0) & (~upper)
    upper_sum=np.longdouble(math.fsum(caps[upper]))
    free_sum=np.longdouble(math.fsum(h[free]))
    free_count=int(free.sum())
    events=[]
    for i in np.flatnonzero(positive):
        enter=(h[i]-delta*caps[i])/q
        leave=h[i]/q
        if enter>0:events.append((float(enter),0,int(i)))
        if leave>0:events.append((float(leave),1,int(i)))
    events.sort(key=lambda t:t[0])
    left=0.;k=0
    ld=np.longdouble(delta);lq=np.longdouble(q)
    while True:
        right=events[k][0] if k<len(events) else math.inf
        root=float((ld*upper_sum+free_sum)/(ld+lq*free_count))
        allowance=32*np.finfo(float).eps*max(1.,abs(left),abs(root),total_cap)
        if root>=left-allowance and root<=right+allowance:
            S=min(total_cap,max(0.,max(left,min(root,right))))
            return np.clip((h-q*S)/delta,0,caps)
        if k==len(events):
            raise ArithmeticError('No scalar root found by breakpoint sweep')
        right=events[k][0]
        while k<len(events) and events[k][0]==right:
            _,kind,i=events[k]
            if kind==0:
                upper_sum-=np.longdouble(caps[i]);free_sum+=np.longdouble(h[i]);free_count+=1
            else:
                free_sum-=np.longdouble(h[i]);free_count-=1
            k+=1
        left=right


def kkt_residual(e,h,caps,delta,q):
    """Infinity-norm projected-gradient residual for the bounded optimum."""
    e=np.asarray(e,dtype=float);h=np.asarray(h,dtype=float);caps=np.asarray(caps,dtype=float)
    gradient=delta*e+q*e.sum()-h
    return float(np.max(np.abs(e-np.clip(e-gradient,0,caps))))


def equilibrium_from_state(x,portfolio,cfg,stock_ceiling=2):
    x=np.asarray(x);portfolio=np.asarray(portfolio)
    if x.ndim!=1 or portfolio.shape!=x.shape:raise ValueError('One state and portfolio are required')
    sigma=cfg.total_spillover/(cfg.n-1)
    q=cfg.beta*sigma;delta=cfg.beta+cfg.effort_cost-q
    grant=cfg.grant*((portfolio==1)|(portfolio==2))
    match=cfg.match*(portfolio==2)
    h=cfg.theta_scale/(1+.5*x)-cfg.beta*grant+match
    e=solve_rank_one(h,(x<stock_ceiling).astype(float),delta,q)
    E=grant+e+sigma*(e.sum()-e)
    return e,E
