"""Finite-horizon recovery contracts, exact on the enumerated shock law."""
from __future__ import annotations
from pathlib import Path
import json, csv, sys
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import lil_matrix
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'incentives'))
from priority_contract_frontier import priority_policies
OUT=Path(__file__).parent/'results'


def q_and_path(z,p,order,K,H):
    n=z.shape[1];order=np.asarray(order)
    ranked=z[:,order]
    completion=np.ceil(np.cumsum(ranked,axis=1)/K)
    qstate=np.where(ranked,np.maximum(H-completion,0),H)
    q=np.zeros(n);q[order]=p@qstate
    per=np.zeros((H,n))
    for t in range(1,H+1):
        per[t-1,order]=p@((~ranked.astype(bool)) | (completion<t))
    assert np.max(np.abs(q-per.sum(axis=0)))<1e-10
    return q,per


def full_lp(z,p,R,w,K,H,tau):
    m,n=z.shape;T=H-1
    # Review completing at t=1,...,H-1 creates H-t periods of service.
    gain=np.arange(H-1,0,-1)
    variables=m*n*T
    c=-np.einsum('s,i,t->sit',p,w,gain).reshape(-1)
    A=lil_matrix((m*n+m*T+1,variables));ub=np.r_[z.reshape(-1),np.full(m*T,K),0.]
    base=H*(1-p@z)
    ub[-1]=-(tau-R@base)
    for s in range(m):
        for i in range(n):
            start=(s*n+i)*T
            A[s*n+i,start:start+T]=1
            A[-1,start:start+T]=-p[s]*R[i]*gain
        for t in range(T):
            A[m*n+s*T+t,(s*n)*T+t:((s+1)*n)*T:T]=1
    r=linprog(c,A_ub=A.tocsr(),b_ub=ub,bounds=(0,1),method='highs')
    assert r.success,r.message
    return float(w@base-r.fun)


def run():
    d=json.loads((OUT/'experiment_inputs.json').read_text())
    z=np.asarray(d['states']);p=np.asarray(d['state_probabilities']);w=np.asarray(d['service_weights'])
    R=np.asarray(d['return_families']['permuted']);H=9;K=3;I=1.25*H*R;fee=.15*H*K
    policies=priority_policies(z,p,R,w,K)
    candidates=[]
    for pol in policies:
        q,path=q_and_path(z,p,pol['priority'],K,H)
        candidates.append({'q':q,'path':path,'order':pol['priority'],'private':float(R@q),'social':float(w@q)})
    rlo=candidates[0]['private'];rhi=max(c['private'] for c in candidates)
    Gsocial=float(I.sum()-rlo);Gmin=float(I.sum()-rhi)
    details=[];rows=[]
    for theta in [0.,.5,1.]:
        B=fee+Gmin+theta*(Gsocial-Gmin);tau=I.sum()+fee-B
        opts=[]
        for c in candidates:
            if c['private']>=tau-1e-9:opts.append((c['social'],c['q'],c['path'],[(1.,c['order'])]))
        for a,b in zip(candidates,candidates[1:]):
            if a['private']<tau<b['private']:
                t=(tau-a['private'])/(b['private']-a['private'])
                q=(1-t)*a['q']+t*b['q'];path=(1-t)*a['path']+t*b['path']
                opts.append((float(w@q),q,path,[(1-t,a['order']),(t,b['order'])]))
        service,q,path,mix=max(opts,key=lambda x:x[0]);grants=I-R*q
        oracle=full_lp(z,p,R,w,K,H,tau)
        assert abs(service-oracle)<1e-7
        assert grants.sum()+fee<=B+1e-8
        assert np.min(np.diff(path,axis=0))>=-1e-12
        rec={'theta':theta,'H':H,'K':K,'budget':float(B),'capacity_cost':fee,'grant_total':float(grants.sum()),
             'private_contributions':float(np.sum(I-grants)),'cumulative_public_service':service,
             'full_time_assignment_LP_value':oracle,'objective_error':abs(service-oracle),
             'mixture':[{'probability':float(t),'priority':list(o)} for t,o in mix],
             'grants':grants.tolist()}
        details.append(rec)
        for t,s in enumerate(path@w,1):rows.append({'theta':theta,'budget':float(B),'period':t,'qualified_service':float(s)})
    (OUT/'recovery_contract_details.json').write_text(json.dumps(details,indent=2)+'\n')
    with (OUT/'recovery_service_paths.csv').open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
    from plot_results import plot_recovery
    plot_recovery()
    summary={'projects':len(w),'H':H,'K':K,'scenarios':len(p),'LP_comparisons':len(details),
             'maximum_objective_error':max(x['objective_error'] for x in details),
             'contracts':[{k:x[k] for k in ['theta','budget','grant_total','private_contributions','cumulative_public_service']} for x in details],
             'interpretation':'One initial correlated invalidation and no new loss during the nine-period episode. Perfect unit-duration review. Conditional prospective trajectories, not national forecasts. Each curve reports its own full grant and capacity budget.'}
    (OUT/'recovery_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':run()
