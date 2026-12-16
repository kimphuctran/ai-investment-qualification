"""Independent active-face checks of the general scalar equilibrium solver."""
from pathlib import Path
from itertools import product
from dataclasses import replace
import argparse
import importlib.util
import json
import sys
import numpy as np
from rank_one_equilibrium import solve_rank_one,kkt_residual,equilibrium_from_state

HERE=Path(__file__).parent

def enumerate_faces(h,caps,delta,q):
    n=len(h);A=delta*np.eye(n)+q*np.ones((n,n));best=None;bestobj=np.inf
    for status in product((0,1,2),repeat=n):
        status=np.asarray(status);free=np.flatnonzero(status==1);bound=np.flatnonzero(status!=1)
        e=np.where(status==2,caps,0.).astype(float)
        if len(free):e[free]=np.linalg.solve(A[np.ix_(free,free)],h[free]-A[np.ix_(free,bound)]@e[bound])
        if np.any(e<-1e-10) or np.any(e>caps+1e-10):continue
        grad=A@e-h
        if np.any(grad[status==0]<-1e-9) or np.any(grad[status==2]>1e-9):continue
        obj=.5*e@A@e-h@e
        if obj<bestobj:bestobj=obj;best=e
    if best is None:raise AssertionError('No feasible active face found')
    return best

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--core',type=Path,
        default=HERE/'reference/fund_core.py');args=parser.parse_args()
    rng=np.random.default_rng(202612160733)
    cases=[]
    for n in range(1,6):
        for _ in range(35):
            h=rng.uniform(-2,4,n);caps=rng.uniform(.05,2,n);caps[rng.random(n)<.18]=0
            delta=float(10**rng.uniform(-1,1));q=float(10**rng.uniform(-2,1))
            if rng.random()<.2:q=0.
            cases.append((h,caps,delta,q))
    cases += [(np.array(h,float),np.array(c,float),d,q) for h,c,d,q in [
        ([1,1,1],[1,1,1],1,1),([0,1,2],[0,1,1],1,0),
        ([5,-2,1],[.2,.3,.4],.5,.1),([0,0],[1,1],1,1),
        ([4,4,4],[.2,.2,.2],.01,2),([1,1],[0,0],1,1)]]
    max_error=max_kkt=0.;upper_count=0
    for h,caps,delta,q in cases:
        got=solve_rank_one(h,caps,delta,q);want=enumerate_faces(h,caps,delta,q)
        max_error=max(max_error,float(np.max(abs(got-want))))
        max_kkt=max(max_kkt,kkt_residual(got,h,caps,delta,q))
        upper_count+=int(np.any((caps>0)&(abs(got-caps)<1e-10)))
    assert max_error<1e-9 and max_kkt<1e-9
    spec=importlib.util.spec_from_file_location('reference_core',args.core)
    core=importlib.util.module_from_spec(spec);sys.modules[spec.name]=core;spec.loader.exec_module(core)
    physical=[];portfolios=[]
    for x in product((1,2),repeat=3):
        for p in product(*(tuple((0,1,2)) if a<2 else (0,) for a in x)):
            physical.append(x);portfolios.append(p)
    xs=np.array(physical);ps=np.array(portfolios)
    frozen_error=0.;count3=0;count27=0
    for c,phi in ((1.,.5),(1.6,.1)):
        cfg=core.Config((1/3,)*3,('a','b','c'),slots=1,effort_cost=c,total_spillover=phi)
        cfg.validate();want_e,want_E=core.equilibrium(xs,ps,cfg)
        for j,(x,p) in enumerate(zip(xs,ps)):
            e,E=equilibrium_from_state(x,p,cfg)
            frozen_error=max(frozen_error,float(np.max(abs(e-want_e[j]))),float(np.max(abs(E-want_E[j]))));count3+=1
        cfg=replace(cfg,weights=(1/27,)*27,countries=tuple(map(str,range(27))),slots=9)
        cfg.validate()
        x=rng.integers(1,3,size=(512,27));p=rng.integers(0,3,size=x.shape);p[x==2]=0
        want_e,want_E=core.equilibrium(x,p,cfg)
        for j in range(len(x)):
            e,E=equilibrium_from_state(x[j],p[j],cfg)
            frozen_error=max(frozen_error,float(np.max(abs(e-want_e[j]))),float(np.max(abs(E-want_E[j]))));count27+=1
    assert frozen_error<1e-12
    result={'active_face_oracle_cases':len(cases),'cases_with_active_positive_upper_bound':upper_count,
      'max_coordinate_difference_from_independent_face_enumeration':max_error,
      'max_projected_gradient_residual':max_kkt,'exhaustive_three_cohort_state_portfolio_pairs':count3,
      'sampled_twenty_seven_cohort_state_portfolio_pairs':count27,
      'max_difference_from_frozen_fast_solver':frozen_error,
      'exhaustive_scope':'All x in {1,2}^3 and eligible direct/matched/no-award portfolios, for nominal and adverse contribution coefficients; review is contribution-equivalent to no award.',
      'general_solver_scope':'Arbitrary finite h, nonnegative finite heterogeneous effort caps, delta>0 and q>=0; upper and lower bounds may bind.',
      'status':'passed'}
    (HERE/'validation.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))

if __name__=='__main__':main()
