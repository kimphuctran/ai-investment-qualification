"""Sequential investment with explicit settlement of contingent commitments.

Physical delivery and the simultaneous contribution game use fund_core.py.
Available budget is continuous. A portfolio reserves its maximum liability
before private effort is observed; only later rounds may use released funds.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
import json
import time
import numpy as np
import fund_core as core

TOL = 1e-10
VARIANTS = ("ratio", "gain", "need_review", "cash_ratio", "wait")


@dataclass(frozen=True)
class Programme:
    id: str
    capital: str = "direct"
    settlement: str = "locked"
    capacity_cost: float = 0.0
    extra_review_slots: int = 0
    shared_slots: int = 9
    gross_budget: float = 54.0

    def validate(self):
        assert self.capital in ("direct", "match", "mixed")
        assert self.settlement in ("locked", "immediate", "lag1")
        assert 0 <= self.capacity_cost <= self.gross_budget
        assert self.extra_review_slots >= 0


@dataclass
class State:
    x: np.ndarray
    v: np.ndarray
    service: np.ndarray
    demand: np.ndarray
    budget: np.ndarray
    pending: np.ndarray

    def repeat(self, n):
        return State(*(np.repeat(getattr(self, k), n, axis=0)
                       for k in self.__dataclass_fields__))

    def take(self, rows):
        return State(*(getattr(self, k)[rows] for k in self.__dataclass_fields__))


def load_config(horizon=9):
    data = json.loads((Path(__file__).parent / "inputs/eu27_exposure_inputs.json").read_text())
    cfg = core.Config(tuple(data["reference_weights"]), tuple(data["country_order"]),
                      horizon=horizon, floor=horizon / 2, name="eu27_contract_analysis")
    cfg.validate()
    return cfg


def initial_state(initial_u, cfg, programme):
    programme.validate()
    s = core.initial_state(initial_u, int(programme.gross_budget-programme.capacity_cost), cfg)
    return State(s.x, s.v, s.service, s.demand,
                 np.full(len(initial_u), programme.gross_budget-programme.capacity_cost,
                         dtype=float), np.zeros(len(initial_u)))


def check_feasible(s, p, cfg, programme):
    assert p.shape == s.x.shape
    assert np.all((0 <= p) & (p <= 3))
    assert np.all(core.TYPE_COST[p].sum(axis=1) <= s.budget + TOL)
    assert np.all(np.count_nonzero(p, axis=1) <= cfg.slots)
    assert np.all(((p == 1) | (p == 2)).sum(axis=1) <= programme.shared_slots)
    assert not np.any(((p == 1) | (p == 2)) & (s.x >= 2))
    assert not np.any((p == 3) & (s.v >= s.x))
    if programme.capital != "mixed":
        assert not np.any(p == (2 if programme.capital == "direct" else 1))


def transition(s, p, cfg, programme, physical_u, reset_u, demand_u):
    check_feasible(s, p, cfg, programme)
    # The existing core validates integer maximum reservations. Flooring a free
    # balance preserves precisely the feasible integer-cost portfolios.
    original = core.State(s.x, s.v, s.service, s.demand,
                          np.floor(s.budget+TOL).astype(np.int16))
    new, info = core.step(original, p, cfg, physical_u, reset_u, demand_u,
                          np.zeros(len(s.budget), dtype=np.int16))
    reserve = core.TYPE_COST[p].sum(axis=1).astype(float)
    payment = info["actual_country"].sum(axis=1) / cfg.tick_value
    unused = np.maximum(0.0, reserve-payment)
    if programme.settlement == "locked":
        released = np.zeros_like(payment)
        pending = s.pending + unused
    elif programme.settlement == "immediate":
        released = unused
        pending = np.zeros_like(payment)
    else:
        released = s.pending
        pending = unused
    budget = s.budget-reserve+released
    assert np.all(budget >= -TOL)
    assert np.allclose(budget+pending+payment, s.budget+s.pending, atol=2e-10)
    info["cash_ticks"] = payment
    info["released_ticks"] = released
    info["unused_new_ticks"] = unused
    return State(new.x, new.v, new.service, new.demand, np.maximum(budget, 0), pending), info


def scores(s, t, cfg, programme, eta, variant):
    obj = np.zeros(len(s.budget), dtype=np.int16)
    base_variant = "ratio" if variant == "cash_ratio" else variant
    out = core.model_scores(s, t, obj, cfg, base_variant)
    if eta > 0 or variant == "cash_ratio":
        empty = np.zeros_like(s.x)
        e0, E0 = core.equilibrium(s.x, empty, cfg)
        active = s.x < 2
        count = active.sum(axis=1)
        sigma = cfg.total_spillover/(cfg.n-1)
        q = cfg.beta*sigma
        a = cfg.beta+cfg.effort_cost-q
        invdiag = 1/a-q/(a*(a+q*count))
        invoff = -q/(a*(a+q*count))
        p0 = -np.expm1(-cfg.delivery*E0)
        for j, dh in enumerate((-cfg.beta*cfg.grant,
                                cfg.match-cfg.beta*cfg.grant)):
            change = cfg.grant+dh*(invdiag+sigma*np.maximum(count-1, 0)*invoff)
            dp = np.maximum(-np.expm1(-cfg.delivery*(E0+change[:, None]))-p0, 0)
            denom = 1 if variant == "gain" else core.TYPE_COST[j+1]
            if variant not in ("need_review", "wait"):
                out[:, :, j] += eta*np.asarray(cfg.weights)[None, :]*dp/2/denom
            if j == 1 and variant == "cash_ratio" and programme.settlement != "locked":
                predicted_e = np.clip(e0+dh*invdiag[:, None], 0, 1)
                paid_ticks = (cfg.grant+cfg.match*predicted_e)/cfg.tick_value
                out[:, :, j] *= 2/paid_ticks
    return out


def greedy(s, t, cfg, programme, eta, ties, variant="ratio"):
    m, n = s.x.shape
    if variant == "wait":
        return np.zeros_like(s.x)
    values = scores(s, t, cfg, programme, eta, variant)
    p = np.zeros_like(s.x)
    budget = s.budget.copy()
    nonreviews = np.zeros(m, dtype=np.int16)
    done = np.zeros(m, dtype=bool)
    rows = np.arange(m)
    for _ in range(cfg.slots):
        allowed = np.stack([(s.x < 2) & (budget[:, None] >= 1-TOL),
                            (s.x < 2) & (budget[:, None] >= 2-TOL),
                            (s.v < s.x) & (budget[:, None] >= 1-TOL)], axis=2)
        allowed[:, :, :2] &= (nonreviews < programme.shared_slots)[:, None, None]
        if programme.capital != "mixed":
            allowed[:, :, 1 if programme.capital == "direct" else 0] = False
        allowed &= (p == 0)[:, :, None] & (~done)[:, None, None]
        current = np.column_stack([np.where(allowed, values, -np.inf).reshape(m, 3*n),
                                   np.zeros(m)])
        chosen = core.argmax_tied(current, ties)
        use = (chosen < 3*n) & (~done) & (current[rows, chosen] > 0)
        rr = rows[use]
        cc, aa = chosen[use]//3, chosen[use] % 3+1
        p[rr, cc] = aa
        budget[rr] -= core.TYPE_COST[aa]
        nonreviews[rr] += aa != 3
        done |= (chosen == 3*n) | (current[rows, chosen] <= 0)
    check_feasible(s, p, cfg, programme)
    return p


def terminal_expected_value(s, p, cfg, programme, eta):
    """Exact expectation for a supplied final portfolio, not its global optimum."""
    check_feasible(s, p, cfg, programme)
    v = np.where(p == 3, s.x, s.v)
    service = np.sum(core.exposure_weights(s.demand, cfg)*v/2, axis=1)
    if eta == 0:
        return service
    _, E = core.equilibrium(s.x, p, cfg)
    probability = -np.expm1(-cfg.delivery*E)*(s.x < 2)
    salvage = np.sum(np.asarray(cfg.weights)[None, :]*(s.x+probability)/2, axis=1)
    return service+eta*salvage


def terminal_choice(s, cfg, programme, eta, ties):
    if eta == 0:
        p = greedy(s, cfg.horizon-1, cfg, programme, 0, ties, "ratio")
        return p, terminal_expected_value(s, p, cfg, programme, 0)
    menu = [greedy(s, cfg.horizon-1, cfg, programme, eta, ties, v) for v in VARIANTS]
    value = np.column_stack([terminal_expected_value(s, p, cfg, programme, eta) for p in menu])
    pick = np.argmax(value, axis=1)
    actions = np.stack(menu, axis=1)[np.arange(len(pick)), pick]
    return actions, value[np.arange(len(pick)), pick]


def choose(s, t, cfg, programme, eta, ties, rng, paths=8, mode="rollout"):
    if t == cfg.horizon-1:
        return terminal_choice(s, cfg, programme, eta, ties)[0]
    if mode == "index":
        return greedy(s, t, cfg, programme, eta, ties, "ratio")
    menu = np.stack([greedy(s, t, cfg, programme, eta, ties, v) for v in VARIANTS], axis=1)
    m, c, n = menu.shape
    rem = cfg.horizon-t
    # Common planning randomness across all root candidates; independent of
    # actual-world draws. Duplicate menus merely repeat the same calculation.
    bank = rng.random((rem, m, paths, n+2))
    tie_bank = rng.random((rem, m, paths, 3*n+1))
    repeated = s.repeat(c*paths)
    first = np.broadcast_to(menu[:, :, None], (m, c, paths, n)).reshape(-1, n).copy()
    total = np.zeros(m*c*paths)
    for j, tt in enumerate(range(t, cfg.horizon-1)):
        def expand(a):
            return np.broadcast_to(a[:, None], (m, c, *a.shape[1:])).reshape(
                m*c*paths, *a.shape[2:])
        uu = expand(bank[j])
        tie = expand(tie_bank[j])
        action = first if tt == t else greedy(repeated, tt, cfg, programme, eta, tie)
        repeated, info = transition(repeated, action, cfg, programme,
                                    uu[:, :n], uu[:, n], uu[:, n+1])
        total += info["base_reward"]
    terminal_ties = np.broadcast_to(tie_bank[-1][:, None],
                                   (m, c, paths, 3*n+1)).reshape(-1, 3*n+1)
    total += terminal_choice(repeated, cfg, programme, eta, terminal_ties)[1]
    values = total.reshape(m, c, paths).mean(axis=2)
    chosen = np.argmax(values, axis=1)
    return menu[np.arange(m), chosen]


def simulate(cfg, programme, eta, world, seed, paths=8, planner_cfg=None, mode="rollout"):
    cfg = replace(cfg, slots=programme.shared_slots+programme.extra_review_slots)
    cfg.validate()
    planned = cfg if planner_cfg is None else replace(
        planner_cfg, slots=cfg.slots, horizon=cfg.horizon)
    planned.validate()
    rng = np.random.default_rng(seed)
    s = initial_state(world.initial, cfg, programme)
    nworld = len(world.initial)
    total = np.zeros(nworld)
    cash = np.full(nworld, programme.capacity_cost, dtype=float)
    effort = np.zeros(nworld)
    released = np.zeros(nworld)
    actions = np.zeros((nworld, 3))
    trajectory = np.zeros((cfg.horizon, nworld))
    begin = time.perf_counter()
    for t in range(cfg.horizon):
        p = choose(s, t, planned, programme, eta, world.ties[t], rng, paths, mode)
        s, info = transition(s, p, cfg, programme,
                             world.physical[t], world.reset[t], world.demand[t])
        total += info["base_reward"]
        cash += info["cash_ticks"]
        effort += info["effort"].sum(axis=1)
        released += info["released_ticks"]
        for k in range(3):
            actions[:, k] += (p == k+1).sum(axis=1)
        trajectory[t] = info["base_reward"]
        assert np.allclose(s.budget+s.pending+cash, programme.gross_budget, atol=5e-9)
    salvage = eta*np.sum(np.asarray(cfg.weights)[None, :]*s.x/2, axis=1)
    return {"objective": total+salvage, "qualified_service": total,
            "uniform_service": s.service.mean(axis=1), "salvage": salvage,
            "paid": cfg.tick_value*cash, "free_budget": cfg.tick_value*s.budget,
            "blocked": cfg.tick_value*s.pending, "effort": effort,
            "released": cfg.tick_value*released, "actions": actions,
            "country_service": s.service, "trajectory": trajectory,
            "runtime_seconds": time.perf_counter()-begin}


def programmes():
    result = []
    for mode in ("direct", "match"):
        for settlement in (("locked",) if mode == "direct" else ("locked", "lag1", "immediate")):
            for cost, extra in ((0, 0), (6, 3), (11, 3), (16, 3)):
                ident = f"{'D' if mode=='direct' else 'M'}_{settlement}_c{cost}"
                result.append(Programme(ident, mode, settlement, cost, extra))
    return result


def environments(base):
    return {
        "nominal": base,
        "more_resets": replace(base, reset_probability=.22, name="more_resets"),
        "lower_delivery": replace(base, delivery=.45, name="lower_delivery"),
        "joint_adverse": replace(base, delivery=.45, effort_cost=1.6,
                                total_spillover=.1, reset_probability=.22,
                                name="joint_adverse"),
    }
