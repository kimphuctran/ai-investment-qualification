"""Two-priority implementation of qualification-contingent co-financing.

Known tools: one-constraint LP duality and uniform-matroid greedy optimisation.
The candidate contribution is the application-specific financing/service frontier.
All examples below are mathematical verification, not empirical EU estimates.
"""
from __future__ import annotations
from dataclasses import dataclass
from itertools import product
from pathlib import Path
import json
import time
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import lil_matrix

OUT=Path(__file__).parent


def expected_reviews(states,p,priority,K):
    z=np.asarray(states,dtype=bool);priority=np.asarray(priority,dtype=int)
    ordered=z[:,priority]
    chosen=ordered & (np.cumsum(ordered,axis=1)<=K)
    y=np.zeros(z.shape[1]);y[priority]=np.asarray(p)@chosen
    return y


def priority_policies(states,p,R,w,K):
    R=np.asarray(R,dtype=float);w=np.asarray(w,dtype=float);n=len(R)
    crossings=[]
    for i in range(n):
        for j in range(i+1,n):
            denom=R[i]-R[j]
            if denom:
                x=(w[j]-w[i])/denom
                if x>0:crossings.append(float(x))
    crossings=sorted(set(crossings))
    lambdas=[0.]
    for j,x in enumerate(crossings):
        lambdas.append((x+crossings[j+1])/2 if j+1<len(crossings) else 2*x+1.)
    result=[];seen=set()
    for lam in lambdas:
        score=w+lam*R
        # At lambda=0 use greater private return as the right-limit tie break.
        priority=tuple(sorted(range(n),key=lambda i:(-score[i],-R[i],i)))
        if priority in seen:continue
        seen.add(priority)
        y=expected_reviews(states,p,priority,K)
        result.append({'lambda_probe':lam,'priority':priority,'y':y,
                       'private_recovery':float(R@y),'social_recovery':float(w@y)})
    assert len(result)<=1+n*(n-1)//2
    for a,b in zip(result,result[1:]):
        assert b['private_recovery']>=a['private_recovery']-1e-8
        assert b['social_recovery']<=a['social_recovery']+1e-8
    return result


def optimise_frontier(states,p,R,w,K,tau):
    """Optimise the priority frontier to a stated financing tolerance.

    ``feasible`` means that the financing inequality is satisfied to
    ``feasibility_tolerance``; any positive residual is reported separately.
    Using one comparison throughout also covers roundoff at the maximum
    attainable financing level without leaving an empty candidate set.
    """
    policies=priority_policies(states,p,R,w,K)
    mx=max(x['private_recovery'] for x in policies)
    tolerance=1e-10*max(1.,abs(float(tau)),abs(mx))
    if tau-mx>tolerance:
        return {'feasible':False,'policies':len(policies),
                'feasibility_tolerance':tolerance,'maximum_private_recovery':mx}
    candidates=[]
    for i,x in enumerate(policies):
        if tau-x['private_recovery']<=tolerance:
            candidates.append((x['social_recovery'],[(i,1.)],x['y']))
    for i,(a,b) in enumerate(zip(policies,policies[1:])):
        lo=a['private_recovery'];hi=b['private_recovery']
        if lo<tau<hi:
            alpha=(tau-lo)/(hi-lo)
            y=(1-alpha)*a['y']+alpha*b['y']
            val=(1-alpha)*a['social_recovery']+alpha*b['social_recovery']
            candidates.append((val,[(i,1-alpha),(i+1,alpha)],y))
    assert candidates
    val,mix,y=max(candidates,key=lambda x:x[0])
    financing=float(np.asarray(R)@y)
    return {'feasible':True,'social_recovery':val,'private_recovery':financing,
            'feasibility_tolerance':tolerance,'finance_shortfall':max(0.,float(tau)-financing),
            'expected_reviews':y.tolist(),'mixture':[
                {'probability':prob,'priority':list(policies[i]['priority'])} for i,prob in mix if prob>1e-10],
            'policies':len(policies)}


def full_scenario_lp(states,p,R,w,K,tau):
    z=np.asarray(states,dtype=int);p=np.asarray(p);R=np.asarray(R);w=np.asarray(w)
    m,n=z.shape;A=lil_matrix((m+1,m*n));rhs=np.r_[np.full(m,K),-tau]
    for j in range(m):
        A[j,j*n:(j+1)*n]=1
        A[m,j*n:(j+1)*n]=-p[j]*R
    result=linprog(-np.outer(p,w).reshape(-1),A_ub=A.tocsr(),b_ub=rhs,
                  bounds=[(0,int(x)) for x in z.reshape(-1)],method='highs')
    if not result.success:
        assert result.status==2,result.message
        return {'feasible':False}
    y=p@result.x.reshape(m,n)
    return {'feasible':True,'social_recovery':float(-result.fun),
            'private_recovery':float(R@y),'expected_reviews':y.tolist()}


def conflict_example():
    states=np.array([[1,1]]);p=np.array([1.]);R=np.array([1.,3.]);w=np.array([2.,1.]);I=R.copy()
    B=2.;K=1;b=np.zeros(2);tau=sum(I-R*b)-B
    f=optimise_frontier(states,p,R,w,K,tau)
    lp=full_scenario_lp(states,p,R,w,K,tau)
    y=np.asarray(f['expected_reviews']);g=I-R*(b+y)
    assert abs(f['social_recovery']-1.5)<1e-10
    assert abs(f['social_recovery']-lp['social_recovery'])<1e-10
    return {'states':states.tolist(),'probabilities':p.tolist(),'private_returns':R.tolist(),
            'social_weights':w.tolist(),'investment_costs':I.tolist(),'public_budget':B,
            'review_slots':K,'required_private_recovery':tau,'contract':f,'grants':g.tolist(),
            'private_contributions':(I-g).tolist(),'full_LP':lp}


def random_checks(seed=20261220):
    rng=np.random.default_rng(seed);errors=[];count=0;max_pol=0;maxsupport=0;infeasible=0
    for n in range(2,9):
        states=np.asarray(list(product([0,1],repeat=n)))
        for rep in range(6):
            p=rng.dirichlet(np.ones(len(states)));R=rng.uniform(.1,3,n);w=rng.uniform(.1,3,n)
            K=int(rng.integers(1,n))
            policies=priority_policies(states,p,R,w,K)
            low=policies[0]['private_recovery'];high=policies[-1]['private_recovery']
            for scale in [0.,.17,.53,.91,1.,1.1]:
                tau=low+scale*(high-low)
                if scale>1:tau=max(tau,high+.01)
                f=optimise_frontier(states,p,R,w,K,tau);lp=full_scenario_lp(states,p,R,w,K,tau)
                assert f['feasible']==lp['feasible'];count+=1
                max_pol=max(max_pol,f['policies'])
                if not f['feasible']:infeasible+=1;continue
                errors.append(abs(f['social_recovery']-lp['social_recovery']))
                maxsupport=max(maxsupport,len(f['mixture']))
                assert f['private_recovery']>=tau-1e-8
    assert max(errors)<1e-8
    return {'seed':seed,'comparisons':count,'infeasible_cases':infeasible,
            'maximum_objective_error':max(errors),'maximum_priority_policies':max_pol,
            'maximum_mixture_support':maxsupport}


def twenty_seven_case(seed=20261221):
    rng=np.random.default_rng(seed);n=27;m=512
    # Common latent groups create a finite, non-independent scenario bank.
    latent=rng.random((m,3))<np.array([.14,.24,.34])
    groups=np.arange(n)%3
    local=rng.random((m,n))<.09
    states=(latent[:,groups]|local).astype(int);p=np.full(m,1/m)
    R=rng.uniform(.5,2,n);w=rng.uniform(.5,2,n);K=9
    policies=priority_policies(states,p,R,w,K)
    lo=policies[0]['private_recovery'];hi=policies[-1]['private_recovery'];tau=.5*(lo+hi)
    t=time.perf_counter();f=optimise_frontier(states,p,R,w,K,tau);tf=time.perf_counter()-t
    t=time.perf_counter();lp=full_scenario_lp(states,p,R,w,K,tau);tlp=time.perf_counter()-t
    assert abs(f['social_recovery']-lp['social_recovery'])<1e-8
    I=R+1.;b=1-p@states;B=sum(I-R*b)-tau
    g=I-R*(b+np.asarray(f['expected_reviews']))
    assert abs(sum(g)-B)<1e-8
    return {'status':'synthetic 27-project verification case, not an estimated EU policy result',
            'seed':seed,'projects':n,'scenarios':m,'review_slots':K,'private_returns':R.tolist(),
            'social_weights':w.tolist(),'investment_costs':I.tolist(),
            'private_recovery_requirement':tau,'public_budget':float(B),'grants':g.tolist(),
            'frontier':f,'full_LP':lp,'objective_error':abs(f['social_recovery']-lp['social_recovery']),
            'timings_one_run_seconds':{'priority_frontier':tf,'full_scenario_LP':tlp},
            'timings_interpretation':'single run only; not a speedup claim'}


def heterogeneous_approval_checks(seed=20261222):
    rng=np.random.default_rng(seed);errors=[];count=0
    for n in range(2,7):
        states=np.asarray(list(product([0,1],repeat=n)))
        for rep in range(4):
            p=rng.dirichlet(np.ones(len(states)))
            R=rng.uniform(.5,2,n);w=rng.uniform(.2,3,n);h=rng.uniform(.15,.95,n)
            if rep==0:h[0]=0. # Review can have zero approval probability.
            effective_R=h*R;effective_w=h*w
            K=int(rng.integers(1,n))
            policies=priority_policies(states,p,effective_R,effective_w,K)
            tau=.3*policies[0]['private_recovery']+.7*policies[-1]['private_recovery']
            f=optimise_frontier(states,p,effective_R,effective_w,K,tau)
            lp=full_scenario_lp(states,p,effective_R,effective_w,K,tau)
            assert f['feasible'] and lp['feasible']
            errors.append(abs(f['social_recovery']-lp['social_recovery']));count+=1
            b=1-p@states;I=R+1.;y=np.asarray(f['expected_reviews'])
            grants=I-R*(b+h*y);B=sum(I-R*b)-tau
            assert np.all(grants>=-1e-10) and np.all(grants<=I+1e-10)
            assert sum(grants)<=B+1e-8
            assert np.all(b+h*y<=1+1e-10)
    assert max(errors)<1e-8
    return {'seed':seed,'comparisons':count,'maximum_objective_error':max(errors),
            'includes_zero_approval_probability':True}

if __name__=='__main__':
    result={'conflict_example':conflict_example(),'random_checks':random_checks(),
            'twenty_seven_case':twenty_seven_case(),'heterogeneous_approval_checks':heterogeneous_approval_checks()}
    (OUT/'priority_contract_audit.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'conflict_example':result['conflict_example'],
      'random_checks':result['random_checks'],'heterogeneous_approval_checks':result['heterogeneous_approval_checks'],
      'twenty_seven_case':{k:result['twenty_seven_case'][k] for k in ['projects','scenarios','objective_error','timings_one_run_seconds']}},indent=2))
