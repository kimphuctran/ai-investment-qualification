"""Boundary regression using a closed-form two-project economic frontier.

One review slot, two certainly revoked projects, finance scores (s,2s),
and service scores (2,1) give value 2 below finance target s, value
3-tau/s on [s,2s], and infeasibility above 2s.  This independent formula
checks monetary rescaling, endpoint admission and numerical residuals.
"""
from pathlib import Path
import json

import numpy as np

from priority_contract_frontier import optimise_frontier


def boundary_checks():
    states=np.array([[1,1]])
    probabilities=np.array([1.])
    public=np.array([2.,1.])
    cases=[]
    for scale in (1e-6,1.,1e6):
        finance=scale*np.array([1.,2.])
        for ratio,expected_value in ((.5,2.),(1.,2.),(1.5,1.5),(2.,1.)):
            tau=ratio*scale
            result=optimise_frontier(states,probabilities,finance,public,1,tau)
            assert result['feasible']
            assert abs(result['social_recovery']-expected_value)<1e-12
            actual_shortfall=max(0.,tau-result['private_recovery'])
            assert actual_shortfall<=result['feasibility_tolerance']
            assert result['finance_shortfall']==actual_shortfall
            cases.append({'kind':'closed_form_feasible','monetary_scale':scale,
                          'target':tau,'expected_service':expected_value,'result':result})

        # A material excess over the known analytic maximum must be rejected.
        tau=2.01*scale
        result=optimise_frontier(states,probabilities,finance,public,1,tau)
        assert not result['feasible']
        assert tau-result['maximum_private_recovery']>result['feasibility_tolerance']
        cases.append({'kind':'closed_form_infeasible','monetary_scale':scale,
                      'target':tau,'result':result})

        # A one-ULP excess may be accepted numerically, but must be disclosed.
        tau=float(np.nextafter(2*scale,np.inf))
        result=optimise_frontier(states,probabilities,finance,public,1,tau)
        assert result['feasible']
        assert 0<result['finance_shortfall']<=result['feasibility_tolerance']
        cases.append({'kind':'roundoff_endpoint','monetary_scale':scale,
                      'target':tau,'result':result})

    # This formerly fell between two inconsistent tolerances and asserted.
    tau=2.+5e-10
    result=optimise_frontier(states,probabilities,np.array([1.,2.]),public,1,tau)
    assert not result['feasible']
    cases.append({'kind':'former_empty_candidate_failure','target':tau,'result':result})

    for tau,feasible in ((0.,True),(1e-8,False)):
        result=optimise_frontier(states,probabilities,np.zeros(2),public,1,tau)
        assert result['feasible']==feasible
        cases.append({'kind':'zero_financing','target':tau,'result':result})

    return {'checks':len(cases),'passed':True,
            'scope':'Analytic two-project frontier and zero-finance boundary; no LP oracle needed.',
            'cases':cases}


if __name__=='__main__':
    result=boundary_checks()
    (Path(__file__).parent/'frontier_boundary_checks.json').write_text(
        json.dumps(result,indent=2)+'\n')
    print(json.dumps({'checks':result['checks'],'passed':result['passed']},indent=2))
