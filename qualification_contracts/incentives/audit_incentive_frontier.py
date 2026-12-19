"""Independent exact/LP checks for qualification-contingent co-financing.

Constructed mathematical cases; these are not estimated EU programme effects.
Run: python audit_incentive_frontier.py
"""
from __future__ import annotations
from itertools import product
from math import log2, comb
from pathlib import Path
import json
import numpy as np
from scipy.optimize import linprog

OUT = Path(__file__).parent


def frontier(states, probabilities, R, I, K):
    R=np.asarray(R,dtype=float); I=np.asarray(I,dtype=float)
    assert np.all(I >= R)
    loss=[]
    for z in states:
        failed=sorted([R[i] for i,v in enumerate(z) if v], reverse=True)
        loss.append(sum(failed[K:]))
    return float(sum(I-R)+np.dot(probabilities,loss))


def lp_minimum(states, probabilities, R, I, K, margin=0.0):
    states=np.asarray(states,dtype=int); probabilities=np.asarray(probabilities,dtype=float)
    R=np.asarray(R,dtype=float); I=np.asarray(I,dtype=float)
    n=len(R); m=len(states)
    # Variables [fixed grants, per-state review probabilities]. Uniform-capacity
    # polytopes are integral, so fractional reviews represent implementable lotteries.
    obj=np.r_[np.ones(n),np.zeros(m*n)]
    constraints=[]; rhs=[]
    for i in range(n):
        row=np.zeros(n+m*n); row[i]=-1
        for s in range(m): row[n+s*n+i]=-R[i]*probabilities[s]
        baseline=R[i]*float(np.dot(probabilities,1-states[:,i]))
        constraints.append(row);rhs.append(baseline-I[i]-margin)
    for s in range(m):
        row=np.zeros(n+m*n);row[n+s*n:n+(s+1)*n]=1
        constraints.append(row);rhs.append(K)
    bounds=[(0,float(x)) for x in I]+[(0,float(z)) for row in states for z in row]
    result=linprog(obj,A_ub=np.asarray(constraints),b_ub=np.asarray(rhs),bounds=bounds,method='highs')
    assert result.success, result.message
    grant=result.x[:n]
    reviews=result.x[n:].reshape(m,n)
    qualified=1-np.asarray(probabilities)@states+np.asarray(probabilities)@reviews
    return {'minimum_grant':float(result.fun),'grants':grant.tolist(),
            'qualification_probabilities':qualified.tolist(),
            'private_surplus':(grant+R*qualified-I).tolist()}


def distribution_summary(states,p):
    z=np.asarray(states); p=np.asarray(p)
    marg=p@z
    pairs={(str(i+1)+','+str(j+1)):float(p@(z[:,i]*z[:,j]))
           for i in range(z.shape[1]) for j in range(i+1,z.shape[1])}
    return {'marginals':marg.tolist(),'pair_joint_probabilities':pairs,
            'shannon_entropy_bits':float(-sum(x*log2(x) for x in p if x))}


def parity_case():
    laws={
      'even':[(0,0,0),(0,1,1),(1,0,1),(1,1,0)],
      'odd':[(0,0,1),(0,1,0),(1,0,0),(1,1,1)]}
    p=[0.25]*4;R=[1]*3;I=[1]*3
    out={}
    for label,states in laws.items():
        entry=distribution_summary(states,p);entry['capacity']={}
        for K in range(4):
            lp=lp_minimum(states,p,R,I,K)
            formula=frontier(states,p,R,I,K)
            assert abs(lp['minimum_grant']-formula)<1e-10
            strict=lp_minimum(states,p,R,I,K,margin=0.01)
            assert abs(strict['minimum_grant']-formula-0.03)<1e-10
            entry['capacity'][str(K)]={'formula_grant':formula,'LP':lp,'strict_0_01':strict}
        entry['extra_slot_cost']=0.5
        entry['grant_saving_K1_to_K2']=entry['capacity']['1']['formula_grant']-entry['capacity']['2']['formula_grant']
        entry['buy_second_slot']=entry['grant_saving_K1_to_K2']>0.5
        out[label]=entry
    return out


def random_lp_checks(seed=20261219):
    rng=np.random.default_rng(seed); residuals=[]; marginal_errors=[];count=0
    for n in range(2,7):
        states=np.asarray(list(product([0,1],repeat=n)))
        for trial in range(8):
            p=rng.dirichlet(np.ones(len(states)))
            R=rng.uniform(0.1,3,n);I=R+rng.uniform(0,2,n)
            gs=[]
            for K in range(n+1):
                f=frontier(states,p,R,I,K);v=lp_minimum(states,p,R,I,K)['minimum_grant']
                residuals.append(abs(f-v));count+=1;gs.append(f)
            for K in range(n):
                expected_order=0
                for z,prob in zip(states,p):
                    vals=sorted([R[i] for i in range(n) if z[i]],reverse=True)
                    expected_order+=prob*(vals[K] if len(vals)>K else 0)
                marginal_errors.append(abs(gs[K]-gs[K+1]-expected_order))
            assert all(gs[K]-gs[K+1]>=gs[K+1]-gs[K+2]-1e-10 for K in range(n-1))
    assert max(residuals)<1e-9
    assert max(marginal_errors)<1e-9
    return {'seed':seed,'LP_instances':count,'maximum_formula_LP_error':max(residuals),
            'maximum_capacity_marginal_error':max(marginal_errors)}


def limited_commitment_case():
    p=0.5;q=1.0;R=0.4;c=0.3;hi=6.;lo=1.;rival=2.
    mean_A=p*hi+(1-p)*lo
    locked_profit=R-c;fast_profit=R*(1-q+q*p)-c
    assert locked_profit>0 and fast_profit<0
    locked_service=mean_A+(1-q)*rival
    fast_service=rival
    assert locked_service-c>fast_service
    return {'type':'constructed two-stage limited-commitment example',
            'parameters':{'high_probability':p,'qualification_loss_probability':q,
                          'private_return':R,'private_cost':c,'high_social_value':hi,
                          'low_social_value':lo,'rival_social_value':rival,
                          'review_cost_A':1,'review_cost_B':2,'locked_free_budget':1,
                          'prompt_free_budget':3,'review_slots':1},
            'locked_private_profit_if_invest':locked_profit,
            'prompt_private_profit_if_invest':fast_profit,
            'locked_equilibrium_investment':True,'prompt_equilibrium_investment':False,
            'locked_service':locked_service,'prompt_service':fast_service,
            'locked_service_minus_private_cost':locked_service-c,
            'prompt_service_minus_private_cost':fast_service,
            'full_commitment_prompt_can_emulate_locked':True,
            'second_review_slot_removes_crowding_out':True}


def three_project_guarantee_case():
    weights=np.array([4.,3.6,3.2]);R=1.;c=.59;q=.5;lottery=np.array([.6,.2,.2])
    def utility(i,invest,guaranteed):
        if not invest[i]:return 0.
        if guaranteed:
            # Target project drawn by contract. If absent, highest-value invested is selected.
            prob=0.
            highest=next((j for j in range(3) if invest[j]),None)
            for target,tprob in enumerate(lottery):
                selected=target if invest[target] else highest
                if selected==i:prob+=tprob
        else:
            prob=float(i==next((j for j in range(3) if invest[j]),None))
        return R*(1-q+q*prob)-c
    ne={}
    for contract in [False,True]:
        profiles=[]
        for x in product([0,1],repeat=3):
            ok=True
            for i in range(3):
                alt=list(x);alt[i]=1-alt[i]
                if utility(i,alt,contract)>utility(i,x,contract)+1e-12:ok=False
            if ok:profiles.append(list(x))
        ne[str(contract)]=profiles
    assert ne['False']==[[1,0,0]] and ne['True']==[[1,1,1]]
    no_commit=4.
    committed=(1-q)*sum(weights)+q*np.dot(lottery,weights)
    return {'weights':weights.tolist(),'private_return':R,'private_cost':c,
            'common_loss_probability':q,'review_slots':1,'promised_lottery':lottery.tolist(),
            'all_pure_equilibria':ne,'discretionary_service':no_commit,
            'committed_service':float(committed),'discretionary_net_service_minus_private_cost':no_commit-c,
            'committed_net_service_minus_private_cost':float(committed-3*c),
            'minimum_investment_gain_under_guarantee_over_all_opponent_profiles':
                min(utility(i,list(x[:i])+[1]+list(x[i:]),True) for i in range(3) for x in product([0,1],repeat=2))}


def symmetric_27_case():
    n=27;q=.22;c=.9;R=1.;fee=.1
    p=[comb(n,j)*q**j*(1-q)**(n-j) for j in range(n+1)]
    rows=[]
    for K in range(n+1):
        recover_ind=sum(prob*min(K,j) for j,prob in enumerate(p))
        recover_common=q*K
        g_ind=max(0,n*(c-R*(1-q))-R*recover_ind)
        g_common=max(0,n*(c-R*(1-q))-R*recover_common)
        rows.append({'K':K,'independent_recoveries':recover_ind,'common_recoveries':recover_common,
                     'minimum_grant_independent':g_ind,'minimum_grant_common':g_common,
                     'total_public_cost_independent':g_ind+fee*K,
                     'total_public_cost_common':g_common+fee*K})
    return {'status':'constructed symmetric 27-project case, no empirical calibration',
            'n':n,'q':q,'private_cost':c,'private_return':R,'capacity_fee_per_slot':fee,
            'optimal_K_independent':min(rows,key=lambda x:x['total_public_cost_independent'])['K'],
            'optimal_K_common':min(rows,key=lambda x:x['total_public_cost_common'])['K'],'rows':rows}

if __name__=='__main__':
    result={'parity':parity_case(),'random_checks':random_lp_checks(),
            'limited_commitment':limited_commitment_case(),
            'review_guarantees':three_project_guarantee_case(),
            'symmetric_27':symmetric_27_case()}
    (OUT/'incentive_frontier_audit.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'random_checks':result['random_checks'],
          'parity':{k:{'G1':v['capacity']['1']['formula_grant'],
                        'G2':v['capacity']['2']['formula_grant'],
                        'buy_second_slot':v['buy_second_slot']} for k,v in result['parity'].items()},
          'review_guarantees':result['review_guarantees'],
          'symmetric_27_best':{k:result['symmetric_27'][k] for k in ['optimal_K_independent','optimal_K_common']}},indent=2))
