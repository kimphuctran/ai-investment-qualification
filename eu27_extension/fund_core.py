"""Economic state, game and transition core extracted without semantic changes.

Only unchanged definitions needed by the non-RL planners are retained. The
core_provenance.json manifest identifies the original source and each AST.
"""


from __future__ import annotations


from dataclasses import dataclass, replace, asdict


import numpy as np


TYPE_COST = np.array([0, 1, 2, 1], dtype=np.int16)  # wait,grant,match,review


OBJECTIVES = ("exposure", "mixed_cohesion", "service_floor")


MIX = np.array([0.0, 0.5, 0.5])


PENALTY = np.array([0.0, 0.0, 1.0])


@dataclass(frozen=True)
class Config:
    weights: tuple
    countries: tuple
    horizon: int = 6
    slots: int = 9
    beta: float = .6
    effort_cost: float = 1.0
    total_spillover: float = .5
    theta_scale: float = .45
    delivery: float = .8
    reset_probability: float = .08
    persistence: float = .6
    tick_value: float = .4
    grant: float = .4
    match: float = .4
    floor: float = 3.0
    name: str = "nominal_2024"

    @property
    def n(self): return len(self.weights)

    def validate(self):
        assert self.n >= 2 and len(self.countries) == self.n
        assert self.slots <= self.n and self.slots >= 1
        assert self.beta > 0 and self.effort_cost > 0
        assert 0 <= self.total_spillover < self.n - 1
        assert abs(sum(self.weights) - 1) < 1e-10 and min(self.weights) > 0
        assert 0 <= self.reset_probability <= 1 and 0 <= self.persistence < 1
        assert self.match <= self.tick_value and self.grant == self.tick_value
        # In the declared parameter range the upper effort bound cannot bind.
        q = self.beta * self.total_spillover / (self.n - 1)
        assert self.theta_scale + self.match - self.beta * self.grant < self.beta + self.effort_cost - q


@dataclass
class State:
    x: np.ndarray
    v: np.ndarray
    service: np.ndarray
    demand: np.ndarray
    budget: np.ndarray

    def copy(self):
        return State(*(z.copy() for z in (self.x, self.v, self.service, self.demand, self.budget)))

    def repeat(self, repeats):
        return State(*(np.repeat(z, repeats, axis=0) for z in (self.x, self.v, self.service, self.demand, self.budget)))


@dataclass
class Worlds:
    initial: np.ndarray
    physical: np.ndarray
    reset: np.ndarray
    demand: np.ndarray
    ties: np.ndarray
    choices: np.ndarray

    def subset(self, take):
        # Slice already generated worlds; do not regenerate a smaller RNG array.
        return Worlds(self.initial[take], self.physical[:, take], self.reset[:, take],
                      self.demand[:, take], self.ties[:, take], self.choices[:, take])


def worlds(rng, episodes, cfg, slots=None):
    K = cfg.slots if slots is None else slots
    return Worlds(rng.random(episodes), rng.random((cfg.horizon, episodes, cfg.n)),
                  rng.random((cfg.horizon, episodes)), rng.random((cfg.horizon, episodes)),
                  rng.random((cfg.horizon, episodes, 3 * cfg.n + 1)),
                  rng.random((cfg.horizon, episodes, K)))


def initial_state(initial_uniform, budget, cfg):
    m = len(initial_uniform)
    return State(np.ones((m, cfg.n), dtype=np.int16), np.ones((m, cfg.n), dtype=np.int16),
                 np.zeros((m, cfg.n)), np.minimum((initial_uniform * cfg.n).astype(np.int16), cfg.n-1),
                 np.broadcast_to(budget, (m,)).astype(np.int16).copy())


def exposure_weights(demand, cfg):
    w = np.broadcast_to(np.asarray(cfg.weights), (len(demand), cfg.n)).copy() * .8
    w[np.arange(len(demand)), demand] *= 1.4 / .8
    return w / w.sum(axis=1, keepdims=True)


def objective_weights(demand, objective, cfg):
    exposure = exposure_weights(demand, cfg)
    mix = MIX[np.asarray(objective)]
    return (1 - mix[:, None]) * exposure + mix[:, None] / cfg.n


def equilibrium(x, portfolio, cfg):
    """Vectorised exact active-set solution of the rank-one Nash system.

    A=aI+q11', q=beta*phi/(N-1), a=beta+c-q. The strictly convex
    potential has one solution. Upper effort bounds are inactive throughout the
    explicitly asserted parameter domain; lower/fixed-zero bounds are solved.
    """
    sigma = cfg.total_spillover / (cfg.n - 1)
    q, a = cfg.beta * sigma, cfg.beta + cfg.effort_cost - cfg.beta * sigma
    g = cfg.grant * ((portfolio == 1) | (portfolio == 2))
    tau = cfg.match * (portfolio == 2)
    h = cfg.theta_scale / (1 + .5 * x) - cfg.beta * g + tau
    active = (x < 2) & (h > 0)
    for _ in range(cfg.n + 1):
        total = (h * active).sum(axis=1) / (a + q * active.sum(axis=1))
        raw = (h - q * total[:, None]) / a
        new_active = active & (raw > 0)
        if np.array_equal(active, new_active): break
        active = new_active
    effort = np.where(active, np.maximum(raw, 0), 0)
    E = g + effort + sigma * (effort.sum(axis=1, keepdims=True) - effort)
    return effort, E


def step(state, portfolio, cfg, physical_u, reset_u, demand_u, objective):
    cost_country = TYPE_COST[portfolio]
    cost = cost_country.sum(axis=1)
    if np.any(cost > state.budget) or np.any((portfolio != 0).sum(axis=1) > cfg.slots):
        raise AssertionError("Infeasible portfolio reserve or administrative throughput")
    if np.any(((portfolio == 1) | (portfolio == 2)) & (state.x >= 2)):
        raise AssertionError("Investment at saturation")
    if np.any((portfolio == 3) & (state.v >= state.x)):
        raise AssertionError("Redundant review")
    qualified = np.where(portfolio == 3, state.x, state.v)
    service = qualified / 2
    effort, E = equilibrium(state.x, portfolio, cfg)
    p = -np.expm1(-cfg.delivery * E) * (state.x < 2)
    new_x = state.x + (physical_u < p)
    new_v = qualified.copy()
    new_v[reset_u < cfg.reset_probability] = 0
    # Map a single uniform to stay or one of N-1 distinct other regimes.
    scaled = np.maximum(0, (demand_u - cfg.persistence) / (1 - cfg.persistence))
    other = np.minimum((scaled * (cfg.n - 1)).astype(np.int16), cfg.n - 2)
    other += other >= state.demand
    new_d = np.where(demand_u < cfg.persistence, state.demand, other)
    new_service = state.service + service
    base = np.sum(objective_weights(state.demand, objective, cfg) * service, axis=1)
    old_def = np.maximum(cfg.floor - state.service, 0).mean(axis=1)
    new_def = np.maximum(cfg.floor - new_service, 0).mean(axis=1)
    shaped = base + PENALTY[objective] * (old_def - new_def)
    exposure = np.sum(exposure_weights(state.demand, cfg) * service, axis=1)
    direct = cfg.grant * ((portfolio == 1) | (portfolio == 2))
    match = cfg.match * effort * (portfolio == 2)
    review = cfg.tick_value * (portfolio == 3)
    actual = direct + match + review
    reserve = cfg.tick_value * cost_country
    if np.max(actual - reserve) > 1e-12: raise AssertionError("Cash exceeds reserved liability")
    out = {"base_reward": base, "shaped_reward": shaped, "exposure": exposure,
           "country_service": service, "actual_country": actual,
           "reserved_country": reserve, "effort": effort,
           "review": (portfolio == 3), "grant": ((portfolio == 1) | (portfolio == 2)),
           "match": (portfolio == 2), "downtime": qualified == 0}
    new_state = State(new_x.astype(np.int16), new_v.astype(np.int16), new_service,
                      new_d.astype(np.int16), (state.budget-cost).astype(np.int16))
    return new_state, out


def argmax_tied(scores, ties):
    maxscore = scores.max(axis=1, keepdims=True)
    tied = scores == maxscore
    return np.argmax(np.where(tied, ties, -1), axis=1)


def model_scores(state, t, objective, cfg, variant="ratio"):
    """Transparent approximate allocation index; rollout evaluates portfolios
    in the exact joint game rather than assuming these indices are optimal.
    """
    M, N = state.x.shape
    w = objective_weights(state.demand, objective, cfg)
    deficit = np.maximum(cfg.floor-state.service, 0)
    h = cfg.horizon-t
    persist = sum((1-cfg.reset_probability)**j for j in range(h))
    future = sum((1-cfg.reset_probability)**j for j in range(max(h-1,0)))
    gap = (state.x-state.v)/2
    floor_extra = np.maximum(cfg.floor-state.service-state.v/2*persist,0)-np.maximum(cfg.floor-state.service-state.x/2*persist,0)
    review = w*gap*persist + PENALTY[objective,None]/N*floor_extra
    if variant == "myopic" or h == 1:
        floor_extra=np.maximum(cfg.floor-state.service-state.v/2,0)-np.maximum(cfg.floor-state.service-state.x/2,0)
        review = w*gap+PENALTY[objective,None]/N*floor_extra
    if variant == "need_review":
        review = gap*(1+np.maximum(cfg.floor-state.service,0))
    scores = np.zeros((M,N,3))
    if variant not in ("myopic","need_review") and h>1:
        # Representative single-target increment about the no-grant equilibrium.
        # It is an allocation heuristic; full portfolio response is solved in step.
        empty=np.zeros_like(state.x)
        e0,E0=equilibrium(state.x,empty,cfg)
        active=(state.x<2);u=active.sum(axis=1)
        sigma=cfg.total_spillover/(N-1);q=cfg.beta*sigma;a=cfg.beta+cfg.effort_cost-q
        invdiag=1/a-q/(a*(a+q*u))
        invoff=-q/(a*(a+q*u))
        p0=-np.expm1(-cfg.delivery*E0)
        for j,dh in enumerate([-cfg.beta*cfg.grant,cfg.match-cfg.beta*cfg.grant]):
            increase=cfg.grant+dh*(invdiag+sigma*np.maximum(u-1,0)*invoff)
            p=-np.expm1(-cfg.delivery*(E0+increase[:,None]))
            benefit=np.maximum(p-p0,0)*future/2
            value=w*benefit+PENALTY[objective,None]/N*np.minimum(deficit,benefit)
            scores[:,:,j]=value/(1 if variant=="gain" else TYPE_COST[j+1])
    scores[:,:,2]=review
    return scores


def greedy_portfolio(state,t,objective,cfg,ties,variant="ratio"):
    M,N=state.x.shape
    if variant=="wait":return np.zeros((M,N),dtype=np.int16)
    scores=model_scores(state,t,objective,cfg,variant)
    portfolio=np.zeros((M,N),dtype=np.int16);budget=state.budget.copy();done=np.zeros(M,bool)
    rows=np.arange(M)
    for slot in range(cfg.slots):
        allowed=np.stack([(state.x<2)&(budget[:,None]>=1),(state.x<2)&(budget[:,None]>=2),
                          (state.v<state.x)&(budget[:,None]>=1)],axis=2)
        allowed&=(portfolio==0)[:,:,None]&(~done)[:,None,None]
        current=np.where(allowed,scores,-np.inf).reshape(M,3*N)
        current=np.column_stack([current,np.zeros(M)])
        selected=argmax_tied(current,ties)
        acts=(selected<3*N)&(~done)
        i,j=selected[acts]//3,selected[acts]%3+1
        # Do not fund zero-valued activities merely because of a random tie.
        profitable=current[rows[acts],selected[acts]]>0
        valid_rows=rows[acts][profitable];i=i[profitable];j=j[profitable]
        portfolio[valid_rows,i]=j;budget[valid_rows]-=TYPE_COST[j]
        done|=(selected==3*N)|(current[rows,selected]<=0)
    return portfolio
