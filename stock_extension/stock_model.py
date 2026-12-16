"""Exact investment model with a configurable engineering-stock ceiling.

Engineering/qualification dynamics and the three-cohort game match the retained
study. Only free reserve is discretised. Actual payments are reported separately
from conservative rounded budget charges. All stochastic branches are integrated.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from functools import lru_cache
from fractions import Fraction
from itertools import product
from time import perf_counter
import numpy as np
from scipy.sparse import coo_matrix, csr_matrix


WEIGHTS = (8.51 / 46.13, 16.92 / 46.13, 20.70 / 46.13)
COUNTRIES = ("FR", "DE", "BE")
N_ACTIONS = 10
ACTION_NAMES = ("wait", "grant_FR", "grant_DE", "grant_BE", "match_FR",
                "match_DE", "match_BE", "review_FR", "review_DE", "review_BE")
RESERVE_TICKS = np.array([0, 1, 1, 1, 2, 2, 2, 1, 1, 1], dtype=np.int16)
FAMILIES = {
    "unrestricted": np.arange(10),
    "direct_only": np.array([0, 1, 2, 3, 7, 8, 9]),
    "matching_only": np.array([0, 4, 5, 6, 7, 8, 9]),
}
RULES = ("locked", "one_period_lag", "prompt")


@dataclass(frozen=True)
class StateSpace:
    cap: int
    initial_stock: int
    x: np.ndarray
    v: np.ndarray
    demand: np.ndarray
    initial: np.ndarray
    local_count: int

    @property
    def size(self):
        return len(self.x)

    def encode(self, x, v, d):
        x, v = np.asarray(x), np.asarray(v)
        local = x * (x + 1) // 2 + v - self.initial_stock * (self.initial_stock + 1) // 2
        return ((local[..., 0] * self.local_count + local[..., 1]) * self.local_count + local[..., 2]) * 3 + d


def state_space(cap, initial_stock):
    assert cap >= 1 and 0 <= initial_stock < cap
    local = np.array([(x, v) for x in range(initial_stock, cap + 1)
                      for v in range(x + 1)], dtype=np.int16)
    combinations = np.array(list(product(range(len(local)), repeat=3)), dtype=np.int16)
    x = np.repeat(local[combinations, 0], 3, axis=0)
    v = np.repeat(local[combinations, 1], 3, axis=0)
    demand = np.tile(np.arange(3, dtype=np.int16), len(combinations))
    empty = StateSpace(cap, initial_stock, x, v, demand, np.zeros(3, dtype=int), len(local))
    initial = empty.encode(np.full((3, 3), initial_stock, dtype=np.int16),
                           np.full((3, 3), initial_stock, dtype=np.int16), np.arange(3))
    return StateSpace(cap, initial_stock, x, v, demand, initial, len(local))


@dataclass(frozen=True)
class Config:
    horizon: int = 6
    stock_cap: int = 2
    initial_stock: int = 1
    ticks: int = 6
    beta: float = 0.6
    effort_cost: float = 1.0
    spillover: float = 0.25
    theta_scale: float = 0.45
    delivery: float = 0.8
    reset_probability: float = 0.08
    persistence: float = 0.6
    grant: float = 0.4
    match: float = 0.4
    review_cost: float = 0.4
    weights: tuple = WEIGHTS

    def validate(self):
        assert self.horizon >= 1 and self.ticks >= 0
        assert self.stock_cap >= 1 and 0 <= self.initial_stock < self.stock_cap
        assert self.beta > 0 and self.effort_cost > 0
        assert 0 <= self.spillover < 1
        assert self.delivery >= 0 and self.theta_scale >= 0
        assert 0 <= self.reset_probability <= 1
        assert 0 <= self.persistence <= 1
        assert self.grant == self.match == self.review_cost == 0.4
        assert min(self.weights) > 0 and abs(sum(self.weights) - 1) < 1e-12


@dataclass
class Kernel:
    config: Config
    space: StateSpace
    transition: tuple
    reward: np.ndarray
    service: np.ndarray
    valid: np.ndarray
    actual_payment: np.ndarray
    effort: np.ndarray
    terminal_engineering: np.ndarray
    maximum_game_residual: float


@lru_cache(maxsize=8192)
def _game(x_tuple, action, beta, c, sigma, theta_scale, grant, match, stock_cap):
    """Independent box-QP active-set calculation; no iterative policy fitting."""
    x = np.asarray(x_tuple)
    g, tau = np.zeros(3), np.zeros(3)
    if 1 <= action <= 3:
        g[action - 1] = grant
    elif 4 <= action <= 6:
        g[action - 4] = grant
        tau[action - 4] = match
    h = theta_scale / (1 + 0.5 * x) - beta * g + tau
    A = np.full((3, 3), beta * sigma)
    np.fill_diagonal(A, beta + c)
    upper = (x < stock_cap).astype(float)
    candidates = []
    for status in product(*[(0, 1, 2) if u else (0,) for u in upper]):
        status = np.array(status)
        free = np.flatnonzero(status == 1)
        fixed = np.flatnonzero(status != 1)
        e = np.where(status == 2, upper, 0.0)
        if len(free):
            e[free] = np.linalg.solve(A[np.ix_(free, free)],
                                     h[free] - A[np.ix_(free, fixed)] @ e[fixed])
        if np.any(e < -1e-10) or np.any(e > upper + 1e-10):
            continue
        grad = A @ e - h
        if any(upper[i] > 0 and ((status[i] == 0 and grad[i] < -1e-10) or
               (status[i] == 2 and grad[i] > 1e-10)) for i in range(3)):
            continue
        candidates.append((float(0.5 * e @ A @ e - h @ e), e))
    if not candidates:
        raise ArithmeticError("No valid contribution equilibrium")
    e = np.clip(min(candidates, key=lambda a: a[0])[1], 0, upper)
    br = np.clip((h - beta * sigma * (e.sum() - e)) / (beta + c), 0, upper)
    residual = float(np.max(np.abs(e - br)))
    E = g + e + sigma * (e.sum() - e)
    return tuple(e), tuple(E), float(g.sum() + tau @ e), residual


def _fraction_solve(A, b):
    n = len(b)
    rows = [list(row) + [rhs] for row, rhs in zip(A, b)]
    for j in range(n):
        pivot = next(i for i in range(j, n) if rows[i][j])
        rows[j], rows[pivot] = rows[pivot], rows[j]
        divisor = rows[j][j]
        rows[j] = [v / divisor for v in rows[j]]
        for i in range(n):
            if i != j:
                factor = rows[i][j]
                rows[i] = [a - factor * b for a, b in zip(rows[i], rows[j])]
    return [rows[i][-1] for i in range(n)]


@lru_cache(maxsize=8192)
def _exact_payment(x_tuple, action, beta, c, sigma, theta_scale, grant, match, review_cost, stock_cap):
    """Cash as a rational number for exact conservative mesh ceilings.

    Model coefficients are the exact decimal rationals supplied in the protocol.
    The floating-point active set is verified with rational KKT conditions;
    complete active-set enumeration is a fallback if the proposed set fails.
    """
    bf, cf, sf, tf, gf, mf, rf = map(lambda z: Fraction(str(z)),
                                    (beta, c, sigma, theta_scale, grant, match, review_cost))
    x = tuple(map(int, x_tuple))
    g = [Fraction(0) for _ in range(3)]
    tau = [Fraction(0) for _ in range(3)]
    if 1 <= action <= 3:
        g[action - 1] = gf
    elif 4 <= action <= 6:
        g[action - 4] = gf
        tau[action - 4] = mf
    upper = [int(xi < stock_cap) for xi in x]
    A = [[bf + cf if i == j else bf * sf for j in range(3)] for i in range(3)]
    h = [tf / (1 + Fraction(xi, 2)) - bf * gi + ti for xi, gi, ti in zip(x, g, tau)]
    ef = _game(x, action if action <= 6 else 0, beta, c, sigma, theta_scale, grant, match, stock_cap)[0]
    proposed = tuple(0 if not upper[i] or ef[i] <= 0 else (2 if ef[i] >= upper[i] else 1)
                     for i in range(3))
    all_status = product(*[(0, 1, 2) if u else (0,) for u in upper])
    for status in (proposed, *all_status):
        free = [i for i in range(3) if status[i] == 1]
        fixed = [i for i in range(3) if status[i] != 1]
        e = [Fraction(upper[i] if status[i] == 2 else 0) for i in range(3)]
        if free:
            rhs = [h[i] - sum(A[i][j] * e[j] for j in fixed) for i in free]
            sol = _fraction_solve([[A[i][j] for j in free] for i in free], rhs)
            for i, ei in zip(free, sol):
                e[i] = ei
        if any(e[i] < 0 or e[i] > upper[i] for i in range(3)):
            continue
        grad = [sum(A[i][j] * e[j] for j in range(3)) - h[i] for i in range(3)]
        if any(upper[i] and ((status[i] == 0 and grad[i] < 0) or
                            (status[i] == 2 and grad[i] > 0) or
                            (status[i] == 1 and grad[i] != 0)) for i in range(3)):
            continue
        return sum(g) + sum(ti * ei for ti, ei in zip(tau, e)) + (rf if action >= 7 else 0)
    raise ArithmeticError("No rational contribution equilibrium")


def build_kernel(cfg=Config()):
    cfg.validate()
    space = state_space(cfg.stock_cap, cfg.initial_stock)
    X, V, DEMAND = space.x, space.v, space.demand
    S = space.size
    valid = np.ones((S, 10), dtype=bool)
    reviewed = np.broadcast_to(V[:, None, :], (S, 10, 3)).copy()
    for a in range(1, 7):
        valid[:, a] = X[:, (a - 1) % 3] < cfg.stock_cap
    for i in range(3):
        valid[:, 7 + i] = V[:, i] < X[:, i]
        reviewed[:, 7 + i, i] = X[:, i]
    effort = np.zeros((S, 10, 3))
    delivery_p = np.zeros_like(effort)
    payment = np.zeros((S, 10))
    residual = 0.0
    for s in range(S):
        for a in range(10):
            e, E, paid, err = _game(tuple(X[s]), a if a <= 6 else 0,
                                    cfg.beta, cfg.effort_cost, cfg.spillover,
                                    cfg.theta_scale, cfg.grant, cfg.match, cfg.stock_cap)
            effort[s, a] = e
            delivery_p[s, a] = -np.expm1(-cfg.delivery * np.asarray(E)) * (X[s] < cfg.stock_cap)
            payment[s, a] = paid + (cfg.review_cost if a >= 7 else 0)
            residual = max(residual, err)
    demand_w = np.full((3, 3), 0.8)
    np.fill_diagonal(demand_w, 1.4)
    demand_w *= np.asarray(cfg.weights)
    demand_w /= demand_w.sum(axis=1, keepdims=True)
    service = reviewed / cfg.stock_cap
    reward = np.sum(demand_w[DEMAND, None, :] * service, axis=-1)
    demand_p = np.full((3, 3), (1 - cfg.persistence) / 2)
    np.fill_diagonal(demand_p, cfg.persistence)
    matrices = []
    for a in range(10):
        rows, cols, probs = [], [], []
        for bits in product((0, 1), repeat=3):
            xp = np.minimum(X + bits, cfg.stock_cap)
            prob_x = np.prod(np.where(bits, delivery_p[:, a], 1 - delivery_p[:, a]), axis=1)
            for d in range(3):
                for z in (0, 1):
                    vp = np.zeros((S, 3), dtype=np.int16) if z else reviewed[:, a]
                    p = prob_x * demand_p[DEMAND, d] * (
                        cfg.reset_probability if z else 1 - cfg.reset_probability)
                    keep = p > 0
                    rows.append(np.flatnonzero(keep))
                    cols.append(space.encode(xp, vp, d)[keep])
                    probs.append(p[keep])
        mat = coo_matrix((np.concatenate(probs), (np.concatenate(rows), np.concatenate(cols))),
                         shape=(S, S)).tocsr()
        mat.sum_duplicates()
        mat.eliminate_zeros()
        assert np.max(np.abs(np.asarray(mat.sum(axis=1)).ravel() - 1)) < 1e-12
        matrices.append(mat)
    assert residual < 1e-11
    assert np.max(payment - 0.4 * RESERVE_TICKS[None, :]) < 1e-12
    terminal = (X / cfg.stock_cap) @ np.asarray(cfg.weights)
    return Kernel(cfg, space, tuple(matrices), reward, service, valid, payment,
                  effort, terminal, residual)


@dataclass
class Finance:
    quantum: float
    budget_units: int
    reserve: np.ndarray
    charged: np.ndarray
    refunds: np.ndarray
    pending_units: np.ndarray
    valid_finance: np.ndarray
    rule: str


def finances(kernel, rule, quantum, extra_budget_units=0):
    if rule not in RULES:
        raise ValueError(rule)
    per_tick = int(round(0.4 / quantum))
    assert abs(per_tick * quantum - 0.4) < 1e-12 and per_tick >= 1
    reserve = RESERVE_TICKS * per_tick
    cfg = kernel.config
    charged = np.zeros(kernel.actual_payment.shape, dtype=np.int32)
    fq = Fraction(str(quantum))
    for x in product(range(cfg.initial_stock, cfg.stock_cap + 1), repeat=3):
        rows = np.all(kernel.space.x == x, axis=1)
        for a in range(10):
            exact = _exact_payment(x, a, cfg.beta, cfg.effort_cost, cfg.spillover,
                                   cfg.theta_scale, cfg.grant, cfg.match, cfg.review_cost, cfg.stock_cap)
            ratio = exact / fq
            charged[rows, a] = (ratio.numerator + ratio.denominator - 1) // ratio.denominator
            assert np.max(np.abs(kernel.actual_payment[rows, a] - float(exact))) < 1e-13
    assert np.min(charged * quantum - kernel.actual_payment) > -1e-12
    assert np.max(charged - reserve[None, :]) <= 0
    refund = reserve[None, :] - charged
    assert int(extra_budget_units) == extra_budget_units and extra_budget_units >= 0
    B = kernel.config.ticks * per_tick + int(extra_budget_units)
    # All pending amounts give a policy defined also under changed game mechanics.
    pending = np.arange(per_tick + 1) if rule == "one_period_lag" else np.array([0])
    valid = np.arange(B + 1)[None, :] + pending[:, None] <= B
    return Finance(quantum, B, reserve, charged, refund, pending, valid, rule)


@dataclass
class Solution:
    kernel: Kernel
    finance: Finance
    family: str
    terminal_weight: float
    policy: np.ndarray
    initial_value: float
    solve_seconds: float
    values_by_remaining: np.ndarray | None = None


def solve(kernel, rule="locked", quantum=0.04, family="unrestricted", terminal_weight=0.0,
          extra_budget_units=0, retain_values=False):
    """Backward induction with exact transition sums on a conservative cash mesh."""
    start = perf_counter()
    f = finances(kernel, rule, quantum, extra_budget_units)
    H, B, R, S = kernel.config.horizon, f.budget_units, len(f.pending_units), kernel.space.size
    b = np.arange(B + 1)
    prev = np.broadcast_to(terminal_weight * kernel.terminal_engineering,
                           (R, B + 1, S)).copy()
    all_values = np.empty((H + 1, R, B + 1, S)) if retain_values else None
    if retain_values:
        all_values[0] = prev
    policy = np.zeros((H, R, B + 1, S), dtype=np.int8)
    for remaining in range(1, H + 1):
        best = np.full_like(prev, -np.inf)
        chosen = np.zeros(prev.shape, dtype=np.int8)
        for a in FAMILIES[family]:
            if f.reserve[a] > B:
                continue
            if rule == "one_period_lag":
                expectation = np.zeros((B + 1, S))
                for refund in np.unique(f.refunds[:, a]):
                    selected = f.refunds[:, a] == refund
                    e = kernel.transition[a].dot(prev[refund].T).T
                    expectation[:, selected] = e[:, selected]
                bp = b[None, :] - f.reserve[a] + f.pending_units[:, None]
                continuation = expectation[np.clip(bp, 0, B)]
            else:
                expectation = kernel.transition[a].dot(prev[0].T).T
                charge = f.reserve[a] if rule == "locked" else f.charged[:, a]
                bp = b[:, None] - charge
                continuation = expectation[np.clip(bp, 0, B), np.arange(S)][None, ...]
            candidate = kernel.reward[:, a][None, None, :] + continuation
            feasible = (b[None, :, None] >= f.reserve[a]) & kernel.valid[:, a][None, None, :]
            feasible = feasible & f.valid_finance[:, :, None]
            better = feasible & (candidate > best)
            best = np.where(better, candidate, best)
            chosen = np.where(better, a, chosen)
        assert np.all(np.isfinite(best[f.valid_finance]))
        best[~f.valid_finance] = 0.0
        policy[H - remaining] = chosen
        prev = best
        if retain_values:
            all_values[remaining] = best
    value = float(prev[0, B, kernel.space.initial].mean())
    return Solution(kernel, f, family, terminal_weight, policy, value,
                    perf_counter() - start, all_values)


def evaluate(solution, true_kernel=None, detailed=False):
    """Exact occupancy propagation, including evaluation under model misspecification.

    Policy sees the actual stocks, qualification, free reserve and settlement
    queue, but its decisions were optimised with the planning kernel.
    """
    start = perf_counter()
    k = true_kernel or solution.kernel
    extra = solution.finance.budget_units - int(round(k.config.ticks * 0.4 / solution.finance.quantum))
    f = finances(k, solution.finance.rule, solution.finance.quantum, extra)
    if k.config.horizon != solution.kernel.config.horizon or f.budget_units != solution.finance.budget_units:
        raise ValueError("Fixed policy evaluation requires identical horizon and initial budget")
    if not np.array_equal(f.pending_units, solution.finance.pending_units):
        raise ValueError("Financial policy domains differ")
    B, R, S = f.budget_units, len(f.pending_units), k.space.size
    mu = np.zeros((R, B + 1, S))
    mu[0, B, k.space.initial] = 1 / 3
    totals = {"qualified_service": 0.0, "uniform_service": 0.0, "actual_cash": 0.0,
              "rounded_charge": 0.0, "gross_reservations": 0.0, "private_effort": 0.0,
              "direct_grants": 0.0, "matched_grants": 0.0, "reviews": 0.0}
    country = np.zeros(3)
    locked = 0.0
    traces = []
    max_mass_error = max_account_error = 0.0
    for t in range(k.config.horizon):
        pol = solution.policy[t]
        nxt = np.zeros_like(mu)
        period = {name: 0.0 for name in totals}
        for a in range(10):
            mass = np.where(pol == a, mu, 0.0)
            if mass.sum() == 0:
                continue
            if np.any(mass[:, :f.reserve[a]] > 1e-15) or np.any(mass[:, :, ~k.valid[:, a]] > 1e-15):
                raise AssertionError("Policy is infeasible under the evaluation state")
            state_mass = mass.sum(axis=(0, 1))
            amount = float(state_mass.sum())
            period["qualified_service"] += float(state_mass @ k.reward[:, a])
            period["uniform_service"] += float(state_mass @ k.service[:, a].mean(axis=1))
            period["actual_cash"] += float(state_mass @ k.actual_payment[:, a])
            period["rounded_charge"] += float(state_mass @ (f.charged[:, a] * f.quantum))
            period["gross_reservations"] += amount * f.reserve[a] * f.quantum
            period["private_effort"] += float(state_mass @ k.effort[:, a].sum(axis=1))
            period["direct_grants"] += amount * (1 <= a <= 3)
            period["matched_grants"] += amount * (4 <= a <= 6)
            period["reviews"] += amount * (a >= 7)
            country += state_mass @ k.service[:, a]
            if f.rule == "locked":
                locked += float(state_mass @ f.refunds[:, a]) * f.quantum
            for r in np.flatnonzero(mass.sum(axis=(1, 2))):
                for refund in np.unique(f.refunds[:, a]):
                    select = f.refunds[:, a] == refund
                    before = np.zeros((B + 1, S))
                    if f.rule == "one_period_lag":
                        rp = int(refund)
                        bp = np.arange(B + 1) - f.reserve[a] + f.pending_units[r]
                    elif f.rule == "prompt":
                        rp = 0
                        bp = np.arange(B + 1) - f.reserve[a] + refund
                    else:
                        rp = 0
                        bp = np.arange(B + 1) - f.reserve[a]
                    use = (bp >= 0) & (bp <= B)
                    before[np.ix_(bp[use], np.flatnonzero(select))] += mass[r][np.ix_(use, select)]
                    nxt[rp] += k.transition[a].T.dot(before.T).T
        for name in totals:
            totals[name] += period[name]
        mu = nxt
        mass_error = abs(float(mu.sum()) - 1)
        free = float(np.sum(mu * np.arange(B + 1)[None, :, None])) * f.quantum
        pending = float(np.sum(mu * f.pending_units[:, None, None])) * f.quantum
        account_error = abs(free + pending + locked + totals["rounded_charge"] - B * f.quantum)
        max_mass_error = max(max_mass_error, mass_error)
        max_account_error = max(max_account_error, account_error)
        if mass_error > 1e-10 or account_error > 1e-9:
            raise AssertionError(("Occupancy/accounting conservation", t, mass_error, account_error))
        physical_mass = mu.sum(axis=(0, 1))
        saturation = float(physical_mass @ (k.space.x == k.config.stock_cap).mean(axis=1))
        mean_stock = float(physical_mass @ k.space.x.mean(axis=1))
        traces.append({"period": t + 1, **period, "free_reserve_after": free,
                       "pending_refund_after": pending, "locked_refund_after": locked,
                       "mean_stock_after": mean_stock, "mean_saturated_fraction_after": saturation})
    terminal = float(np.sum(mu * k.terminal_engineering[None, None, :]))
    value = totals["qualified_service"] + solution.terminal_weight * terminal
    output = {**totals, "terminal_engineering": terminal, "objective": value,
              "remaining_free_reserve": free, "pending_refund": pending,
              "locked_unused_commitment": locked,
              "numerical_withholding": totals["rounded_charge"] - totals["actual_cash"],
              "max_mass_error": max_mass_error, "max_account_error": max_account_error,
              "evaluation_seconds": perf_counter() - start,
              "service_FR": float(country[0]), "service_DE": float(country[1]),
              "service_BE": float(country[2])}
    if true_kernel is None and abs(value - solution.initial_value) > 1e-10:
        raise AssertionError(("Bellman/occupancy disagreement", value, solution.initial_value))
    if detailed:
        output["periods"] = traces
    return output


def describe(solution):
    return {"config": asdict(solution.kernel.config), "settlement": solution.finance.rule,
            "cash_quantum": solution.finance.quantum, "family": solution.family,
            "initial_budget": solution.finance.budget_units * solution.finance.quantum,
            "terminal_weight": solution.terminal_weight, "initial_value": solution.initial_value,
            "solve_seconds": solution.solve_seconds, "state_count": solution.kernel.space.size,
            "financial_state_count": int(solution.finance.valid_finance.sum()),
            "physical_states": "initial_stock<=x_i<=stock_cap, 0<=v_i<=x_i, three exposure regimes",
            "maximum_game_residual": solution.kernel.maximum_game_residual}


if __name__ == "__main__":
    import json
    kernel = build_kernel()
    for rule in RULES:
        sol = solve(kernel, rule)
        print(json.dumps({**describe(sol), **evaluate(sol)}), flush=True)
