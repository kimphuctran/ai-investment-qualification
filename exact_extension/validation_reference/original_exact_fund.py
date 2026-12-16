"""Finite-horizon capability co-investment fund.

All structural parameters are synthetic. Observed adoption rates may enter only
the service/exposure weights of equal-size beneficiary cohorts. This module has
no network access and no dependency on the earlier static HCLM model.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict, replace
from itertools import product
from typing import Sequence
import numpy as np

COUNTRIES = ("FR", "DE", "BE")
ACTION_NAMES = (
    "wait", "grant_FR", "grant_DE", "grant_BE",
    "match_FR", "match_DE", "match_BE",
    "review_FR", "review_DE", "review_BE",
)
ACTION_COST = np.array([0, 1, 1, 1, 2, 2, 2, 1, 1, 1], dtype=np.int16)
LOCAL_PAIRS = np.array([(0, 0), (1, 0), (1, 1), (2, 0), (2, 1), (2, 2)], dtype=np.int16)
LOCAL_COMBINATIONS = np.array(list(product(range(6), repeat=3)), dtype=np.int16)
JOINT_X = LOCAL_PAIRS[LOCAL_COMBINATIONS, 0]
JOINT_V = LOCAL_PAIRS[LOCAL_COMBINATIONS, 1]
X = np.repeat(JOINT_X, 3, axis=0)
V = np.repeat(JOINT_V, 3, axis=0)
DEMAND = np.tile(np.arange(3, dtype=np.int16), 216)
N_STATES, N_ACTIONS = len(X), len(ACTION_NAMES)
DELIVERY_BITS = np.array(list(product((0, 1), repeat=3)), dtype=np.int16)


@dataclass(frozen=True)
class Config:
    horizon: int = 6
    budget: int = 6
    weights: tuple[float, float, float] = (8.51 / 46.13, 16.92 / 46.13, 20.70 / 46.13)
    beta: float = 0.6
    effort_cost: float = 1.0
    spillover: float = 0.25
    theta_scale: float = 0.45
    delivery: float = 0.8
    reset_probability: float = 0.08
    persistence: float = 0.6
    grant: float = 0.4
    match: float = 0.4
    tick_value: float = 0.4
    name: str = "nominal_2024_small"

    def validate(self):
        assert self.horizon >= 1 and self.budget >= 0
        assert self.beta > 0 and self.effort_cost > 0
        assert 0 <= self.spillover < 1
        assert self.theta_scale >= 0 and self.delivery >= 0
        assert 0 <= self.reset_probability <= 1
        assert 0 <= self.persistence <= 1
        assert self.grant == self.tick_value and self.match <= self.tick_value
        w = np.asarray(self.weights)
        assert np.all(w > 0) and abs(w.sum() - 1) < 1e-10

    def to_dict(self):
        return asdict(self)


def encode(x: np.ndarray, v: np.ndarray, d: np.ndarray | int) -> np.ndarray:
    """Encode valid local pairs; vectorised over leading dimensions."""
    x, v = np.asarray(x, dtype=np.int16), np.asarray(v, dtype=np.int16)
    local = x * (x + 1) // 2 + v
    return ((local[..., 0] * 6 + local[..., 1]) * 6 + local[..., 2]) * 3 + d


INITIAL_STATES = encode(np.ones((3, 3), dtype=np.int16), np.ones((3, 3), dtype=np.int16), np.arange(3))


def demand_weights(cfg: Config) -> np.ndarray:
    mult = np.full((3, 3), 0.8)
    np.fill_diagonal(mult, 1.4)
    weights = mult * np.asarray(cfg.weights)
    return weights / weights.sum(axis=1, keepdims=True)


def demand_transition(cfg: Config) -> np.ndarray:
    out = np.full((3, 3), (1 - cfg.persistence) / 2)
    np.fill_diagonal(out, cfg.persistence)
    return out


def action_terms(action: int, cfg: Config) -> tuple[np.ndarray, np.ndarray, int | None]:
    g, tau = np.zeros(3), np.zeros(3)
    review = None
    if 1 <= action <= 3:
        g[action - 1] = cfg.grant
    elif 4 <= action <= 6:
        g[action - 4] = cfg.grant
        tau[action - 4] = cfg.match
    elif 7 <= action <= 9:
        review = action - 7
    return g, tau, review


def follower_equilibrium(x: Sequence[int], action: int, cfg: Config) -> dict:
    """Exact box-QP active-set oracle for the unique stage Nash equilibrium.

    National marginal valuations depend only on synthetic physical scope, not
    Eurostat adoption. The same convex potential generates each own-action FOC.
    A fixed zero bound is handled once, avoiding degenerate free coordinates.
    """
    x = np.asarray(x, dtype=float)
    g, tau, _ = action_terms(action, cfg)
    theta = cfg.theta_scale / (1 + 0.5 * x)
    upper = (x < 2).astype(float)
    A = np.full((3, 3), cfg.beta * cfg.spillover)
    np.fill_diagonal(A, cfg.beta + cfg.effort_cost)
    h = theta - cfg.beta * g + tau
    choices = [(0, 1, 2) if upper[i] > 0 else (0,) for i in range(3)]
    candidates = []
    for status in product(*choices):  # 0=lower,1=free,2=upper
        status = np.asarray(status)
        free = np.flatnonzero(status == 1)
        fixed = np.flatnonzero(status != 1)
        e = np.where(status == 2, upper, 0.0)
        if len(free):
            e[free] = np.linalg.solve(A[np.ix_(free, free)], h[free] - A[np.ix_(free, fixed)] @ e[fixed])
        if np.any(e < -1e-10) or np.any(e > upper + 1e-10):
            continue
        grad = A @ e - h
        if any(upper[i] > 0 and ((status[i] == 0 and grad[i] < -1e-9) or
                                 (status[i] == 2 and grad[i] > 1e-9)) for i in range(3)):
            continue
        candidates.append((0.5 * e @ A @ e - h @ e, e))
    if not candidates:
        raise ArithmeticError("No feasible game equilibrium found")
    e = min(candidates, key=lambda item: item[0])[1]
    e = np.clip(e, 0, upper)
    br = np.clip((h - cfg.beta * cfg.spillover * (e.sum() - e)) / (cfg.beta + cfg.effort_cost), 0, upper)
    residual = float(np.max(np.abs(e - br)))
    E = g + e + cfg.spillover * (e.sum() - e)
    return {"effort": e, "effective_input": E, "A": A, "h": h,
            "upper": upper, "best_response_residual": residual}


@dataclass
class Kernel:
    config: Config
    reward: np.ndarray
    authorised_reward: np.ndarray
    reviewed: np.ndarray
    probabilities: np.ndarray
    next_states: np.ndarray
    valid: np.ndarray
    delivery_probabilities: np.ndarray
    effort: np.ndarray
    actual_spend: np.ndarray
    worst_reserve: np.ndarray
    game_residual: float
    guard: bool = True

    def feasible_by_budget(self) -> np.ndarray:
        budgets = np.arange(self.config.budget + 1)
        return self.valid[None, :, :] & (ACTION_COST[None, None, :] <= budgets[:, None, None])


def build_kernel(cfg: Config, guard: bool = True, fixed_response: bool = False) -> Kernel:
    cfg.validate()
    weights = demand_weights(cfg)
    P = demand_transition(cfg)
    reviewed = np.repeat(V[:, None, :], N_ACTIONS, axis=1)
    valid = np.ones((N_STATES, N_ACTIONS), dtype=bool)
    effort = np.zeros((N_STATES, N_ACTIONS, 3))
    delivery_p = np.zeros_like(effort)
    actual = np.zeros((N_STATES, N_ACTIONS))
    residual = 0.0
    cache = {}
    for s in range(N_STATES):
        for a in range(N_ACTIONS):
            g, tau, reviewer = action_terms(a, cfg)
            if 1 <= a <= 6:
                country = (a - 1) % 3
                valid[s, a] = X[s, country] < 2
            if reviewer is not None:
                valid[s, a] = V[s, reviewer] < X[s, reviewer]
                reviewed[s, a, reviewer] = X[s, reviewer]
            # Reviews and waiting generate the same national stage game.
            game_action = a if a <= 6 and not fixed_response else 0
            key = (tuple(X[s]), game_action)
            if key not in cache:
                cache[key] = follower_equilibrium(X[s], game_action, cfg)
            game = cache[key]
            e = game["effort"]
            E = g + e + cfg.spillover * (e.sum() - e)
            effort[s, a] = e
            delivery_p[s, a] = (1 - np.exp(-cfg.delivery * E)) * (X[s] < 2)
            actual[s, a] = g.sum() + tau @ e + (cfg.tick_value if reviewer is not None else 0)
            residual = max(residual, game["best_response_residual"])
    auth_reward = np.sum(weights[DEMAND, None, :] * reviewed / 2, axis=2)
    reward = auth_reward.copy() if guard else np.broadcast_to(np.sum(weights[DEMAND] * X / 2, axis=1)[:, None], auth_reward.shape).copy()
    # Exactly 8 physical increments x 3 demand states x 2 observed resets.
    probabilities = np.empty((N_STATES, N_ACTIONS, 48), dtype=np.float64)
    next_states = np.empty((N_STATES, N_ACTIONS, 48), dtype=np.int16)
    k = 0
    for bits in DELIVERY_BITS:
        physical = np.minimum(X[:, None, :] + bits, 2)
        physical = np.broadcast_to(physical, reviewed.shape)
        p_delivery = np.prod(np.where(bits, delivery_p, 1 - delivery_p), axis=2)
        for new_d in range(3):
            for reset in (0, 1):
                v_new = np.zeros_like(reviewed) if reset else reviewed
                next_states[:, :, k] = encode(physical, v_new, new_d)
                probabilities[:, :, k] = p_delivery * P[DEMAND, new_d, None] * (cfg.reset_probability if reset else 1 - cfg.reset_probability)
                k += 1
    reserve = np.broadcast_to(ACTION_COST * cfg.tick_value, actual.shape).copy()
    assert np.max(np.abs(probabilities.sum(axis=2) - 1)) < 1e-12
    assert np.min(probabilities) >= 0
    assert np.max(actual - reserve) < 1e-12
    return Kernel(cfg, reward, auth_reward, reviewed, probabilities, next_states,
                  valid, delivery_p, effort, actual, reserve, residual, guard)


def solve_dp(kernel: Kernel, uncertainty: Sequence[Kernel] | None = None, lookahead: int | None = None) -> dict:
    """Exact finite-horizon DP; optional state/action-rectangular robust set.

    Robust transition uncertainty is selected afresh at each state/action, not
    a hidden fixed scenario. A short lookahead re-solves a truncated horizon at
    every decision without pretending to be the full-horizon optimum. For that
    truncated policy the initial_value field is None; use exact policy
    evaluation, because the computed full-horizon optimum is not its value.
    """
    models = list(uncertainty) if uncertainty is not None else [kernel]
    cfg = kernel.config
    H = cfg.horizon
    value = np.zeros((H + 1, cfg.budget + 1, N_STATES), dtype=np.float64)
    policy = np.zeros((H, cfg.budget + 1, N_STATES), dtype=np.int8)
    valid = kernel.feasible_by_budget()
    for remaining in range(1, H + 1):
        previous = value[remaining - 1]
        for b in range(cfg.budget + 1):
            candidates = np.full((N_STATES, N_ACTIONS), -np.inf)
            for a in range(N_ACTIONS):
                if ACTION_COST[a] > b:
                    continue
                vals = []
                for model in models:
                    nxt = previous[b - ACTION_COST[a]][model.next_states[:, a]]
                    vals.append(model.reward[:, a] + np.sum(model.probabilities[:, a] * nxt, axis=1))
                candidates[:, a] = np.min(vals, axis=0)
            candidates[~valid[b]] = -np.inf
            policy[H - remaining, b] = np.argmax(candidates, axis=1)
            value[remaining, b] = np.max(candidates, axis=1)
    if lookahead is not None:
        policy = np.stack([policy[H - min(H - t, lookahead)] for t in range(H)])
    full_value = float(value[H, cfg.budget, INITIAL_STATES].mean())
    return {"policy": policy, "value_by_remaining": value if lookahead is None else None,
            "initial_value": full_value if lookahead is None else None,
            "full_horizon_optimal_value": full_value,
            "kind": "robust_dp" if uncertainty else ("lookahead" if lookahead else "exact_dp")}


def initial_state(initial_uniforms: np.ndarray) -> np.ndarray:
    return INITIAL_STATES[np.minimum((initial_uniforms * 3).astype(int), 2)]


def sample_step(kernel: Kernel, state: np.ndarray, action: np.ndarray, uniform: np.ndarray) -> np.ndarray:
    """Fixed five uniforms per period: three delivery, reset, next demand."""
    new_x = X[state] + (uniform[:, :3] < kernel.delivery_probabilities[state, action]).astype(np.int16)
    new_v = kernel.reviewed[state, action].copy()
    new_v[uniform[:, 3] < kernel.config.reset_probability] = 0
    P_cdf = np.cumsum(demand_transition(kernel.config), axis=1)
    new_d = np.sum(uniform[:, 4, None] > P_cdf[DEMAND[state]], axis=1)
    return encode(new_x, new_v, new_d).astype(np.int16)


def make_worlds(seed: int, episodes: int, horizon: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    return rng.random(episodes), rng.random((horizon, episodes, 5))


def policy_actions(policy: np.ndarray | str, t: int, budget: np.ndarray, state: np.ndarray, kernel: Kernel) -> np.ndarray:
    if isinstance(policy, str):
        if policy == "static_equal":
            # Precommitted grant-review pairs, one per equal-size cohort.
            schedule = (1, 7, 2, 8, 3, 9)
            action = np.full(len(state), schedule[t % 6], dtype=np.int16)
            feasible = kernel.valid[state, action] & (ACTION_COST[action] <= budget)
            return np.where(feasible, action, 0)
        if policy == "wait":
            return np.zeros(len(state), dtype=np.int16)
        raise ValueError(policy)
    return policy[t, budget, state].astype(np.int16)


def evaluate(policy: np.ndarray | str, kernel: Kernel, worlds: tuple[np.ndarray, np.ndarray],
             frozen_record: bool = False, return_trace: bool = False) -> dict:
    """Paired-rollout evaluator with explicit protected/unprotected accounting.

    frozen_record is a labelled information-update ablation: policy and deployed
    service follow a certificate record that ignores publicly observed resets.
    Independent true qualification still resets, allowing stale exposure to be
    measured. It does not change engineering stocks or the follower game.
    """
    initial_u, uniforms = worlds
    cfg = kernel.config
    n = len(initial_u)
    state = initial_state(initial_u)
    budget = np.full(n, cfg.budget, dtype=np.int16)
    true_v = V[state].copy()
    reward_total = np.zeros(n)
    authorised_total = np.zeros(n)
    unverified_total = np.zeros(n)
    country_service = np.zeros((n, 3))
    actual_spend = np.zeros(n)
    reserve_spend = np.zeros(n)
    private_effort = np.zeros((n, 3))
    actions = np.zeros((n, N_ACTIONS), dtype=np.int16)
    downtime = np.zeros((n, 3), dtype=np.int16)
    trace = []
    weight = demand_weights(cfg)
    for t in range(cfg.horizon):
        action = policy_actions(policy, t, budget, state, kernel)
        if np.any(~kernel.valid[state, action]) or np.any(ACTION_COST[action] > budget):
            raise AssertionError("Policy attempted an infeasible financial/programme action")
        before_x = X[state]
        record_v = kernel.reviewed[state, action]
        if frozen_record:
            for i in range(3):
                selected = action == 7 + i
                true_v[selected, i] = before_x[selected, i]
            deployed = record_v
        else:
            true_v = record_v.copy()
            deployed = record_v if kernel.guard else before_x
        qualified = np.minimum(deployed, true_v)
        unverified = deployed - qualified
        weights_now = weight[DEMAND[state]]
        service = deployed / 2
        reward_total += np.sum(weights_now * service, axis=1)
        authorised_total += np.sum(weights_now * qualified / 2, axis=1)
        unverified_total += np.sum(weights_now * unverified / 2, axis=1)
        country_service += service
        downtime += (true_v == 0) & (before_x > 0)
        actual_spend += kernel.actual_spend[state, action]
        reserve_spend += kernel.worst_reserve[state, action]
        private_effort += kernel.effort[state, action]
        actions[np.arange(n), action] += 1
        new_state = sample_step(kernel, state, action, uniforms[t])
        if frozen_record:
            reset = uniforms[t, :, 3] < cfg.reset_probability
            true_v[reset] = 0
            # Preserve the old qualification record in policy state, even though
            # the independent measurement above records actual invalidation.
            new_state = encode(X[new_state], record_v, DEMAND[new_state]).astype(np.int16)
        budget -= ACTION_COST[action]
        if return_trace:
            trace.append({"t": t, "state": state.copy(), "action": action.copy(),
                          "next_state": new_state.copy(), "budget": budget.copy()})
        state = new_state
    out = {"return": reward_total, "authorised_return": authorised_total,
           "unverified_exposure": unverified_total, "country_service": country_service,
           "actual_spend": actual_spend, "reserve_spend": reserve_spend,
           "unused_reserved_match": reserve_spend - actual_spend,
           "private_effort": private_effort, "actions": actions,
           "qualification_downtime": downtime, "remaining_budget": budget}
    if return_trace:
        out["trace"] = trace
    return out


def q_learning(kernel: Kernel, train_seeds: Sequence[int], checkpoints: Sequence[int],
               validation_worlds: Sequence[tuple[np.ndarray, np.ndarray]],
               output_callback=None) -> dict:
    """Independent tabular finite-horizon sampled Q-learning replicates.

    No transition kernel/DP value is used in the TD target. Sample_step provides
    simulator interactions. Each replicate has its own random generator, Q table
    and visit counts. Checkpoint selection uses validation worlds only.
    """
    cfg = kernel.config
    seeds = list(train_seeds)
    n_seeds = len(seeds)
    H, B = cfg.horizon, cfg.budget
    shape = (n_seeds, H, B + 1, N_STATES, N_ACTIONS)
    q = np.empty(shape, dtype=np.float32)
    for t in range(H):
        q[:, t] = H - t  # Valid upper bound on remaining protected service.
    count = np.zeros(shape, dtype=np.uint32)
    valid = kernel.feasible_by_budget()
    rngs = [np.random.default_rng(seed) for seed in seeds]
    # Per-generator buffers preserve independence while avoiding six million
    # Python generator calls. No training random stream is shared across seeds.
    max_episodes = max(checkpoints)
    buffer_size = 4096
    row = np.arange(n_seeds)
    history = []
    saved = {}
    for first in range(1, max_episodes + 1, buffer_size):
        size = min(buffer_size, max_episodes - first + 1)
        randomness = np.stack([rng.random((size, H, 8)) for rng in rngs], axis=1)
        initial = np.stack([rng.random(size) for rng in rngs], axis=1)
        for offset in range(size):
            episode = first + offset
            state = initial_state(initial[offset])
            budget = np.full(n_seeds, B, dtype=np.int16)
            epsilon = max(0.05, 1.0 - 0.95 * episode / (0.8 * max_episodes))
            for t in range(H):
                u = randomness[offset, :, t]
                allowed = valid[budget, state]
                values = q[row, t, budget, state].copy()
                values[~allowed] = -np.inf
                # Uniform selection among exact greedy ties, using one fresh
                # variate; no perturbation of values or the TD target.
                tied = values == values.max(axis=1, keepdims=True)
                tie_rank = np.minimum((u[:, 6] * tied.sum(axis=1)).astype(int), tied.sum(axis=1) - 1)
                greedy = np.argmax(np.cumsum(tied, axis=1) > tie_rank[:, None], axis=1)
                rank = np.minimum((u[:, 7] * allowed.sum(axis=1)).astype(int), allowed.sum(axis=1) - 1)
                explore = np.argmax(np.cumsum(allowed, axis=1) > rank[:, None], axis=1)
                action = np.where(u[:, 5] < epsilon, explore, greedy)
                next_state = sample_step(kernel, state, action, u[:, :5])
                next_budget = budget - ACTION_COST[action]
                reward = kernel.reward[state, action]
                if t + 1 == H:
                    target = reward
                else:
                    next_values = q[row, t + 1, next_budget, next_state].copy()
                    next_values[~valid[next_budget, next_state]] = -np.inf
                    target = reward + np.max(next_values, axis=1)
                idx = (row, np.full(n_seeds, t), budget, state, action)
                count[idx] += 1
                alpha = np.maximum(count[idx], 1).astype(float) ** -0.6
                q[idx] += alpha * (target - q[idx])
                state, budget = next_state, next_budget
            if episode in checkpoints:
                pol = greedy_q_policy(q, valid)
                means = []
                for j in range(n_seeds):
                    means.append(float(evaluate(pol[j], kernel, validation_worlds[j])["return"].mean()))
                record = {"episodes": episode, "epsilon": epsilon,
                          "validation_mean": float(np.mean(means)),
                          "validation_seed_means": means,
                          "visited_state_actions": [int(np.count_nonzero(count[j])) for j in range(n_seeds)]}
                history.append(record)
                saved[episode] = pol.copy()
                if output_callback:
                    output_callback(record, pol)
    best = max(history, key=lambda record: (record["validation_mean"], -record["episodes"]))
    return {"policy": saved[best["episodes"]], "selected_checkpoint": best["episodes"],
            "history": history, "visits": [int(np.count_nonzero(count[j])) for j in range(n_seeds)],
            "train_seeds": seeds}


def greedy_q_policy(q: np.ndarray, valid: np.ndarray) -> np.ndarray:
    values = q.copy()
    values = np.where(valid[None, None], values, -np.inf)
    return np.argmax(values, axis=-1).astype(np.int8)

