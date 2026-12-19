"""Independent exact LP audit of the single-finance-constraint review frontier."""
import itertools
import json
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.optimize import linprog


def review_vector(order, patterns, probs, capacity):
    served = np.zeros_like(patterns, dtype=float)
    for z, row in zip(patterns, served):
        invalid = [i for i in order if z[i]]
        row[invalid[:capacity]] = 1
    return probs @ served


def candidate_orders(w, r):
    n = len(w)
    crossings = sorted(set(
        Fraction(int(w[j] - w[i]), int(r[i] - r[j]))
        for i in range(n) for j in range(i + 1, n)
        if r[i] != r[j] and Fraction(int(w[j] - w[i]), int(r[i] - r[j])) > 0
    ))
    lambdas = [Fraction(0), *crossings,
               (crossings[-1] + 1 if crossings else Fraction(1))]
    orders = set()
    for lam in lambdas:
        for direction in (-1, 1):
            order = tuple(sorted(range(n), key=lambda i:
                          (-(Fraction(int(w[i])) + lam * int(r[i])),
                           direction * int(r[i]), i)))
            orders.add(order)
    return sorted(orders), crossings


def policy_lp(vectors, w, r, tau):
    finance = vectors @ r
    value = vectors @ w
    return linprog(-value, A_ub=[-finance], b_ub=[-tau],
                   A_eq=[np.ones(len(vectors))], b_eq=[1],
                   bounds=(0, None), method="highs")


def main():
    rng = np.random.default_rng(2026121902)
    n = 6
    patterns = np.array(list(itertools.product((0, 1), repeat=n)), dtype=int)
    permutations = list(itertools.permutations(range(n)))
    maximum_error = 0
    max_support = 0
    checks = []
    for instance in range(24):
        w = rng.integers(1, 15, n)
        r = rng.integers(1, 15, n)
        probs = rng.uniform(.01, 1, len(patterns)); probs /= probs.sum()
        capacity = instance % 4 + 1
        full = np.array([review_vector(o, patterns, probs, capacity)
                         for o in permutations])
        orders, crossings = candidate_orders(w, r)
        reduced = np.array([review_vector(o, patterns, probs, capacity)
                            for o in orders])
        max_finance = np.max(full @ r)
        for factor in (-.1, .6, .9, .98, 1):
            tau = factor * max_finance
            exact = policy_lp(full, w, r, tau)
            small = policy_lp(reduced, w, r, tau)
            assert exact.success and small.success
            error = abs(exact.fun - small.fun)
            maximum_error = max(maximum_error, error)
            active = int(np.sum(small.x > 1e-8))
            max_support = max(max_support, active)
            assert error < 1e-9
            assert active <= 2
        infeasible = policy_lp(reduced, w, r, max_finance + 0.1)
        assert infeasible.status == 2
        checks.append({"instance": instance, "capacity": capacity,
                       "crossings": len(crossings),
                       "candidate_orders": len(orders),
                       "full_permutations": len(permutations)})
    out = {"scope": "Fixed known shock law; one aggregate financing inequality; fixed project set",
           "models": 24, "feasible_LP_comparisons": 120,
           "infeasibility_checks": 24, "max_objective_discrepancy": maximum_error,
           "max_number_active_priority_orders": max_support, "instances": checks}
    Path(__file__).with_suffix('.json').write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps({k:v for k,v in out.items() if k != 'instances'}, indent=2))


if __name__ == '__main__':
    main()
