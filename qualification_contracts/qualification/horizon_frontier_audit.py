"""Independent checks of the finite-recovery-horizon financing corollary."""
import itertools
import json
from pathlib import Path

import numpy as np

from frontier_audit import candidate_orders, policy_lp


def state_service(order, z, k, horizon):
    q = horizon * (1 - np.asarray(z, dtype=float))
    rank = 0
    for i in order:
        if z[i]:
            rank += 1
            completion = (rank + k - 1) // k
            q[i] = max(horizon - completion, 0)
    return q


def expected_service(order, patterns, probs, k, horizon):
    return probs @ np.array([state_service(order, z, k, horizon)
                             for z in patterns])


def scalar_schedule_check(rng):
    n = 5
    counts = 0
    maximum_error = 0.0
    for k, horizon in ((1, 2), (2, 2), (1, 4), (2, 4), (3, 4), (1, 6)):
        for _ in range(3):
            score = rng.uniform(.01, 4, n)
            order = np.argsort(-score)
            for z0 in itertools.product((0, 1), repeat=n):
                z = np.asarray(z0)
                ids = np.flatnonzero(z)
                baseline = horizon * float(score @ (1-z))
                optimum = baseline
                # q=0 means not reviewed before the final useful completion.
                # Every positive q corresponds to completion horizon-q.
                for values in itertools.product(range(horizon), repeat=len(ids)):
                    if any(values.count(v) > k for v in range(1, horizon)):
                        continue
                    value = baseline + float(score[ids] @ np.asarray(values))
                    optimum = max(optimum, value)
                    counts += 1
                ordered = float(score @ state_service(order, z, k, horizon))
                maximum_error = max(maximum_error, abs(ordered - optimum))
    assert maximum_error < 1e-10
    return {"feasible_state_schedules_enumerated": counts,
            "max_scalar_value_error": maximum_error}


def frontier_check(rng):
    n = 6
    patterns = np.array(list(itertools.product((0, 1), repeat=n)), dtype=int)
    permutations = list(itertools.permutations(range(n)))
    max_error = 0.0
    max_support = 0
    max_participation_error = 0.0
    count = 0
    for model in range(12):
        k = model % 3 + 1
        horizon = (2, 3, 6, 8)[model // 3]
        w, r = rng.integers(1, 14, (2, n))
        probs = rng.uniform(.05, 1, len(patterns)); probs /= probs.sum()
        all_q = np.array([expected_service(o, patterns, probs, k, horizon)
                          for o in permutations])
        orders, _ = candidate_orders(w, r)
        candidate_q = np.array([expected_service(o, patterns, probs, k, horizon)
                                for o in orders])
        maximum_private = np.max(all_q @ r)
        for factor in (0, .8, .97, .995, 1):
            tau = factor * maximum_private
            full = policy_lp(all_q, w, r, tau)
            reduced = policy_lp(candidate_q, w, r, tau)
            assert full.success and reduced.success
            max_error = max(max_error, abs(full.fun - reduced.fun))
            active = int(np.sum(reduced.x > 1e-8))
            max_support = max(max_support, active)
            assert active <= 2
            q = reduced.x @ candidate_q
            investments = horizon * r + 1.0
            budget = investments.sum() - tau
            grants = investments - r * q
            assert np.all(grants >= -1e-9)
            assert np.all(grants <= investments + 1e-9)
            assert grants.sum() <= budget + 1e-9
            payoff = r * q - (investments - grants)
            max_participation_error = max(max_participation_error,
                                          float(np.max(np.abs(payoff))))
            count += 1
    assert max_error < 1e-9
    return {"models": 12, "feasible_LP_comparisons": count,
            "full_permutations_per_model": 720,
            "max_frontier_value_error": max_error,
            "maximum_active_orders": max_support,
            "max_weak_participation_residual": max_participation_error}


def main():
    rng = np.random.default_rng(2026121903)
    result = {
        "scope": "Fixed projects; one initial shock; finite recovery horizon; unit reviews; known shock law",
        "scalar_priority": scalar_schedule_check(rng),
        "contract_frontier": frontier_check(rng),
    }
    Path(__file__).with_suffix('.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
