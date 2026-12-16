"""Independent checks of settlement, inherited dynamics and final decisions."""
from dataclasses import replace
from itertools import product
from pathlib import Path
import json
import numpy as np
import contract_model as m


def run():
    cfg = m.core.Config((8.51/46.13,16.92/46.13,20.70/46.13),
                        ("FR","DE","BE"),slots=1,horizon=6)
    p = m.Programme("check",capital="mixed",shared_slots=1,gross_budget=6)
    bank = m.core.worlds(np.random.default_rng(998211),256,cfg)
    old = m.core.initial_state(bank.initial,6,cfg)
    new = m.initial_state(bank.initial,cfg,p)
    max_error = 0.0
    for t in range(cfg.horizon):
        a = m.core.greedy_portfolio(old,t,np.zeros(256,dtype=int),cfg,bank.ties[t])
        old, oi = m.core.step(old,a,cfg,bank.physical[t],bank.reset[t],bank.demand[t],
                               np.zeros(256,dtype=int))
        new, ni = m.transition(new,a,cfg,p,bank.physical[t],bank.reset[t],bank.demand[t])
        for key in ("x","v","service","demand","budget"):
            max_error=max(max_error,float(np.max(np.abs(getattr(old,key)-getattr(new,key)))))
        assert np.array_equal(oi["base_reward"],ni["base_reward"])
    assert max_error==0
    rng=np.random.default_rng(998212)
    terminal_error=0.0
    expected_error=0.0
    for _ in range(100):
        s=m.initial_state(rng.random(1),cfg,p)
        s.x=rng.integers(1,3,(1,3),dtype=np.int16)
        s.v=np.asarray([[rng.integers(0,int(x)+1) for x in s.x[0]]],dtype=np.int16)
        s.budget[:]=rng.integers(0,7)
        ties=rng.random((1,10))
        portfolios=[]
        for row in product(range(4),repeat=3):
            a=np.asarray([row],dtype=np.int16)
            try: m.check_feasible(s,a,cfg,p)
            except AssertionError: continue
            portfolios.append(a)
        exact=max(float(m.terminal_expected_value(s,a,cfg,p,0)[0]) for a in portfolios)
        _, got=m.terminal_choice(s,cfg,p,0,ties)
        terminal_error=max(terminal_error,abs(exact-float(got[0])))
        for a in portfolios:
            _,E=m.core.equilibrium(s.x,a,cfg)
            prob=-np.expm1(-cfg.delivery*E[0])*(s.x[0]<2)
            current=float(np.sum(m.core.exposure_weights(s.demand,cfg)*np.where(a==3,s.x,s.v)/2))
            expectation=0.0
            for bits in product((0,1),repeat=3):
                bits=np.asarray(bits)
                weight=float(np.prod(np.where(bits,prob,1-prob)))
                expectation+=weight*(current+2*np.dot(cfg.weights,(s.x[0]+bits)/2))
            value=float(m.terminal_expected_value(s,a,cfg,p,2)[0])
            expected_error=max(expected_error,abs(expectation-value))
    assert terminal_error<1e-12 and expected_error<1e-12
    # One award at t=0 followed by wait: compare the predetermined release date.
    balances={}
    for settlement in ("locked","immediate","lag1"):
        pp=replace(p,settlement=settlement)
        s=m.initial_state(np.array([.5]),cfg,pp)
        rows=[]
        for t in range(3):
            a=np.asarray([[2,0,0] if t==0 else [0,0,0]],dtype=np.int16)
            s,info=m.transition(s,a,cfg,pp,np.ones((1,3)),np.ones(1),np.zeros(1))
            rows.append([float(s.budget[0]),float(s.pending[0]),float(info['released_ticks'][0])])
        balances[settlement]=rows
    assert balances['lag1'][0][0]==balances['locked'][0][0]
    assert abs(balances['lag1'][1][0]-balances['immediate'][0][0])<1e-12
    report={"frozen_dynamics_max_error":max_error,"terminal_review_max_error":terminal_error,
            "enumerated_terminal_expectation_max_error":expected_error,
            "settlement_balances":balances,"status":"passed"}
    (Path(__file__).parent/'implementation_checks.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)


if __name__=='__main__':run()
