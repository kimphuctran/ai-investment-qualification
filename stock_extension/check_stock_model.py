"""Independent checks of state encoding and positive terminal expectations."""
from dataclasses import replace
from pathlib import Path
import json
import numpy as np
import stock_model as m

HERE=Path(__file__).parent

def main():
    checks=[]
    for cap,start in ((2,1),(3,1),(2,0)):
        cfg=replace(m.Config(),stock_cap=cap,initial_stock=start,horizon=1)
        k=m.build_kernel(cfg);s=k.space
        assert np.array_equal(s.encode(s.x,s.v,s.demand),np.arange(s.size))
        assert np.all(s.v<=s.x) and np.all(s.x<=cap) and np.all(s.x>=start)
        assert k.reward.min()>=0 and k.reward.max()<=1+1e-14
        max_terminal=0.
        for a in range(10):
            weighted_next=np.zeros(s.size)
            for i,x in enumerate(s.x):
                e,E,_,_=m._game(tuple(x),a if a<=6 else 0,cfg.beta,cfg.effort_cost,
                                 cfg.spillover,cfg.theta_scale,cfg.grant,cfg.match,cap)
                p=-np.expm1(-cfg.delivery*np.asarray(E))*(x<cap)
                weighted_next[i]=np.dot(cfg.weights,(x+p)/cap)
            # Compare the first-moment formula with the full sparse enumeration
            # of all deliveries, reset branches and exposure transitions.
            enumerated=k.transition[a].dot(k.terminal_engineering)
            err=float(np.max(np.abs(weighted_next-enumerated)))
            max_terminal=max(max_terminal,err)
            assert err<2e-14
        for eta in (0.,.5,2.):
            for family in ('direct_only','matching_only'):
                locked=m.solve(k,'locked',family=family,terminal_weight=eta)
                prompt=m.solve(k,'prompt',family=family,terminal_weight=eta)
                assert abs(locked.initial_value-prompt.initial_value)<1e-13
        checks.append({'stock_cap':cap,'initial_stock':start,'physical_states':s.size,
                       'encoded_states_verified':s.size,'maximum_terminal_expectation_error':max_terminal,
                       'one_period_settlement_invariance':True,'maximum_game_best_response_residual':k.maximum_game_residual})
    result={'status':'passed','configurations':checks}
    (HERE/'results').mkdir(exist_ok=True)
    (HERE/'results/independent_checks.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
