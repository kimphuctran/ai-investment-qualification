"""Exact joint selection, grants and contingent reviews on a finite law.

This is a mixed-integer formulation, not a claim of polynomial-time portfolio
selection. Selected portfolios are implemented by the two-priority frontier.
"""
from __future__ import annotations
from pathlib import Path
import csv
import json
import sys
import numpy as np
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import lil_matrix

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'incentives'))
from priority_contract_frontier import optimise_frontier

OUT=Path(__file__).parent/'results'


def solve_portfolio(states,p,w,R,I,b,h,K,B,fee):
    m,n=states.shape
    nvars=n+m*n
    c=np.r_[-w*b,-np.outer(p,w*h).reshape(-1)]
    # One row for every scenario capacity, one per scenario/project activation,
    # and one exact ex-ante public-budget row (grants and prepaid capacity).
    A=lil_matrix((m+m*n+1,nvars))
    ub=np.zeros(A.shape[0]); lb=np.full(A.shape[0],-np.inf)
    for s in range(m):
        A[s,n+s*n:n+(s+1)*n]=1; ub[s]=K
        for i in range(n):
            row=m+s*n+i
            A[row,n+s*n+i]=1; A[row,i]=-states[s,i]
    A[-1,:n]=I-R*b
    A[-1,n:]=-np.outer(p,R*h).reshape(-1)
    ub[-1]=B-fee
    integrality=np.r_[np.ones(n),np.zeros(m*n)]
    result=milp(c,integrality=integrality,bounds=Bounds(np.zeros(nvars),np.ones(nvars)),
                constraints=LinearConstraint(A.tocsr(),lb,ub),
                options={'mip_rel_gap':1e-9,'time_limit':45.})
    if result.status==2:
        return {'feasible':False,'status':int(result.status)}
    if not result.success:
        return {'feasible':result.x is not None,'certified':False,'status':int(result.status),
                'message':result.message,'mip_gap':float(result.mip_gap) if result.x is not None else None}
    chosen=np.flatnonzero(result.x[:n]>.5)
    if len(chosen)==0:
        return {'feasible':True,'certified':True,'selected':[],'service':0.,'mip_gap':float(result.mip_gap)}
    tau=float(np.sum(I[chosen]-R[chosen]*b[chosen])-B+fee)
    front=optimise_frontier(states[:,chosen],p,R[chosen]*h[chosen],w[chosen]*h[chosen],K,tau)
    assert front['feasible']
    y=np.asarray(front['expected_reviews'])
    qual=b[chosen]+h[chosen]*y
    grants=I[chosen]-R[chosen]*qual
    service=float(w[chosen]@qual)
    error=abs(service+result.fun)
    assert error<1e-7,(error,K,B)
    assert grants.sum()+fee<=B+1e-7
    return {'feasible':True,'certified':True,'status':int(result.status),
            'selected':chosen.tolist(),'service':service,'grant_total':float(grants.sum()),
            'private_contributions':float(np.sum(I[chosen]-grants)),
            'mip_gap':float(result.mip_gap),'two_priority_reimplementation_error':error,
            'mixture_support':len(front['mixture']),
            'contract':front,'grants':grants.tolist()}


def run():
    d=json.loads((OUT/'experiment_inputs.json').read_text())
    z=np.asarray(d['states']);p=np.asarray(d['state_probabilities']);w=np.asarray(d['service_weights'])
    b=np.asarray(d['base_qualification']);h=np.asarray(d['review_success'])
    R=np.asarray(d['return_families']['permuted']);I=1.25*R
    all_results=[]; table=[]
    for B in [4.,8.,12.]:
        for K in [0,1,3,6,9]:
            fee=.15*K
            result=solve_portfolio(z,p,w,R,I,b,h,K,B,fee)
            result.update({'budget':B,'K':K,'fee':fee,'alignment':'permuted'})
            all_results.append(result)
            print(json.dumps({k:result.get(k) for k in ['budget','K','certified','service','mip_gap','message']}),flush=True)
            if result.get('certified'):
                table.append({k:result.get(k) for k in ['budget','K','fee','service','grant_total','private_contributions','mip_gap','two_priority_reimplementation_error','mixture_support']}|{'selected_count':len(result['selected'])})
            (OUT/'portfolio_selection_details.json').write_text(json.dumps(all_results,indent=2)+'\n')
    if table:
        with (OUT/'portfolio_selection.csv').open('w',newline='') as f:
            wr=csv.DictWriter(f,fieldnames=list(table[0]));wr.writeheader();wr.writerows(table)
    winners=[]
    for B in [4.,8.,12.]:
        complete=[x for x in all_results if x['budget']==B and x.get('certified')]
        if len(complete)!=5:continue
        best=max(complete,key=lambda x:x['service'])
        winners.append({k:best[k] for k in ['budget','K','fee','service','grant_total','private_contributions']}|
                       {'selected_count':len(best['selected']),'selected_country_codes':[d['country_order'][i] for i in best['selected']]})
    summary={'cases':len(all_results),'certified_cases':sum(x.get('certified',False) for x in all_results),
             'maximum_mip_gap':max((x['mip_gap'] for x in all_results if x.get('certified')),default=None),
             'maximum_reimplementation_error':max((x.get('two_priority_reimplementation_error',0.) for x in all_results if x.get('certified')),default=None),
             'best_over_evaluated_capacities':winners,
             'scope':'Exact portfolio optimisation at each reported K; K chosen only from {0,1,3,6,9}. Synthetic mechanism inputs with observed exposure weights; country selections are not national policy recommendations.'}
    (OUT/'portfolio_selection_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':run()
