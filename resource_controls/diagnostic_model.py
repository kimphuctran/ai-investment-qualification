"""Instrumented replication and nested-randomness rollout diagnostics.

The immutable reference modules implement all physical and financial mechanics.
Only rollout's planning draw layout changes for the nested-path diagnostic.
"""
from __future__ import annotations
from dataclasses import replace
from pathlib import Path
import sys
import time
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'reference'))
import contract_model as model

MAX_PLANNING_PATHS=64


def nested_choose(s,t,cfg,programme,eta,ties,rng,paths=8):
    """Use a common 64-path planning bank and retain its first `paths` paths.

    Each count therefore has identical marginal sampling to reference rollout,
    and all counts consume the same number of generator draws at each decision.
    Candidate portfolios remain the reference five-rule menu.
    """
    assert 1 <= paths <= MAX_PLANNING_PATHS
    if t==cfg.horizon-1:
        return model.terminal_choice(s,cfg,programme,eta,ties)[0]
    menu=np.stack([model.greedy(s,t,cfg,programme,eta,ties,v) for v in model.VARIANTS],axis=1)
    m,c,n=menu.shape
    rem=cfg.horizon-t
    bank=rng.random((rem,m,MAX_PLANNING_PATHS,n+2))[:,:,:paths,:]
    tie_bank=rng.random((rem,m,MAX_PLANNING_PATHS,3*n+1))[:,:,:paths,:]
    repeated=s.repeat(c*paths)
    first=np.broadcast_to(menu[:,:,None],(m,c,paths,n)).reshape(-1,n).copy()
    total=np.zeros(m*c*paths)
    for j,tt in enumerate(range(t,cfg.horizon-1)):
        def expand(a):
            return np.broadcast_to(a[:,None],(m,c,*a.shape[1:])).reshape(m*c*paths,*a.shape[2:])
        uu=expand(bank[j]);tie=expand(tie_bank[j])
        action=first if tt==t else model.greedy(repeated,tt,cfg,programme,eta,tie)
        repeated,info=model.transition(repeated,action,cfg,programme,uu[:,:n],uu[:,n],uu[:,n+1])
        total+=info['base_reward']
    terminal_ties=np.broadcast_to(tie_bank[-1][:,None],(m,c,paths,3*n+1)).reshape(m*c*paths,3*n+1)
    total+=model.terminal_choice(repeated,cfg,programme,eta,terminal_ties)[1]
    values=total.reshape(m,c,paths).mean(axis=2)
    chosen=np.argmax(values,axis=1)
    return menu[np.arange(m),chosen]


def simulate(cfg,programme,world,seed,paths=8,planner_cfg=None,nested=False):
    cfg=replace(cfg,slots=programme.shared_slots+programme.extra_review_slots)
    cfg.validate()
    planned=cfg if planner_cfg is None else replace(planner_cfg,slots=cfg.slots,horizon=cfg.horizon)
    planned.validate()
    rng=np.random.default_rng(seed)
    s=model.initial_state(world.initial,cfg,programme)
    nworld=len(world.initial)
    total=np.zeros(nworld);cash=np.full(nworld,programme.capacity_cost,dtype=float)
    effort=np.zeros(nworld);released=np.zeros(nworld)
    actions=np.zeros((nworld,3));trajectory=np.zeros((cfg.horizon,nworld))
    keys=['pre_budget','pre_blocked','pre_review_backlog','pre_saturation',
          'post_saturation','review_ceiling','capital_awards','reviews',
          'used_slots','slot_filled','review_capacity_blocked','review_budget_blocked',
          'unfunded_review_backlog','shared_capital_blocked','post_budget','reset',
          'new_delivery','pre_qualified_service','post_qualified_service',
          'cash_payment','maximum_reservation','period_uniform_service']
    diagnostics={k:np.zeros((cfg.horizon,nworld)) for k in keys}
    max_ledger_error=0.
    begin=time.perf_counter()
    for t in range(cfg.horizon):
        if nested:
            p=nested_choose(s,t,planned,programme,0.,world.ties[t],rng,paths)
        else:
            p=model.choose(s,t,planned,programme,0.,world.ties[t],rng,paths)
        cap=((p==1)|(p==2)).sum(axis=1);rev=(p==3).sum(axis=1)
        used=cap+rev
        reservation=model.core.TYPE_COST[p].sum(axis=1)
        after_reserve=s.budget-reservation
        backlog=(s.v<s.x)
        remaining_review=backlog&(p==0)
        remaining_capital=(s.x<2)&(p==0)
        cap_cost=1 if programme.capital=='direct' else 2
        values={
          'pre_budget':cfg.tick_value*s.budget,
          'pre_blocked':cfg.tick_value*s.pending,
          'pre_review_backlog':backlog.sum(axis=1),
          'pre_saturation':(s.x==2).mean(axis=1),
          'review_ceiling':np.minimum(np.minimum(cfg.slots,np.floor(s.budget+1e-10)),backlog.sum(axis=1)),
          'capital_awards':cap,'reviews':rev,'used_slots':used,
          'slot_filled':used==cfg.slots,
          'review_capacity_blocked':(used==cfg.slots)&remaining_review.any(axis=1)&(after_reserve>=1-1e-10),
          'review_budget_blocked':remaining_review.any(axis=1)&(after_reserve<1-1e-10),
          'unfunded_review_backlog':remaining_review.sum(axis=1),
          'shared_capital_blocked':(cap==programme.shared_slots)&remaining_capital.any(axis=1)&(after_reserve>=cap_cost-1e-10),
          'reset':world.reset[t]<cfg.reset_probability,
          'pre_qualified_service':np.sum(model.core.exposure_weights(s.demand,cfg)*s.v/2,axis=1),
          'maximum_reservation':reservation*cfg.tick_value,
        }
        old_x=s.x
        old_balance=s.budget+s.pending
        s,info=model.transition(s,p,cfg,programme,world.physical[t],world.reset[t],world.demand[t])
        total+=info['base_reward'];cash+=info['cash_ticks']
        effort+=info['effort'].sum(axis=1);released+=info['released_ticks']
        for k in range(3):actions[:,k]+=(p==k+1).sum(axis=1)
        trajectory[t]=info['base_reward']
        residual=cfg.tick_value*(s.budget+s.pending+cash-programme.gross_budget)
        local=cfg.tick_value*(s.budget+s.pending+info['cash_ticks']-old_balance)
        max_ledger_error=max(max_ledger_error,float(np.max(np.abs(residual))),float(np.max(np.abs(local))))
        assert np.all(np.abs(residual)<1e-10) and np.all(np.abs(local)<1e-10)
        values.update({'post_budget':cfg.tick_value*s.budget,
                       'post_saturation':(s.x==2).mean(axis=1),
                       'new_delivery':(s.x-old_x).sum(axis=1),
                       'post_qualified_service':np.sum(model.core.exposure_weights(s.demand,cfg)*s.v/2,axis=1),
                       'cash_payment':info['cash_ticks']*cfg.tick_value,
                       'period_uniform_service':info['country_service'].mean(axis=1)})
        for k,v in values.items():diagnostics[k][t]=v
    if cfg.reset_probability==0:
        assert np.all(np.diff(diagnostics['period_uniform_service'],axis=0)>=-1e-14)
    return {'objective':total,'qualified_service':total,
            'uniform_service':s.service.mean(axis=1),'salvage':np.zeros(nworld),
            'paid':cash*cfg.tick_value,'free_budget':s.budget*cfg.tick_value,
            'blocked':s.pending*cfg.tick_value,'effort':effort,'released':released*cfg.tick_value,
            'actions':actions,'country_service':s.service,'trajectory':trajectory,
            **{'diag_'+k:v for k,v in diagnostics.items()},
            'runtime_seconds':time.perf_counter()-begin,'max_ledger_error':max_ledger_error}
