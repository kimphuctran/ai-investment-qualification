"""Exact checks for qualification-recovery theory; no empirical calibration.

Run: python qualification_checks.py
Requires numpy and scipy.  Scientific claims concern one recovery episode:
one initial invalidation set, deterministic reviews, no later invalidations,
and sufficient time to finish every review.  Unit review times for K>1.
"""
from __future__ import annotations

import itertools
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp

OUT = Path(__file__).resolve().parent


def all_patterns(n):
    return np.array(list(itertools.product((0, 1), repeat=n)), dtype=int)


def recovery_loss(z, w, k=1):
    """Optimal unit-duration review loss, including review-completion period."""
    selected = sorted((float(wi) for zi, wi in zip(z, w) if zi), reverse=True)
    return sum(wi * math.ceil(r / k) for r, wi in enumerate(selected, 1))


def pair_loss(z, w, durations):
    n = len(z)
    return sum(w[i] * durations[i] * z[i] for i in range(n)) + sum(
        min(w[i] * durations[j], w[j] * durations[i]) * z[i] * z[j]
        for i in range(n) for j in range(i + 1, n)
    )


def permutation_loss(order, w, durations):
    elapsed = 0.0
    result = 0.0
    for i in order:
        elapsed += durations[i]
        result += w[i] * elapsed
    return result


def comonotone_expectation(x, w, p, k=1):
    order = np.argsort(-np.asarray(p), kind="stable")
    probs = np.asarray(p)[order]
    value = 0.0
    z = np.zeros(len(x), dtype=int)
    for r, i in enumerate(order):
        z[i] = 1
        nextp = probs[r + 1] if r + 1 < len(p) else 0.0
        value += (probs[r] - nextp) * recovery_loss(z * x, w, k)
    return float(value)


def check_single_reviewer(rng):
    maximum_error = 0.0
    subsets = 0
    schedules = 0
    for _ in range(12):
        n = 6
        w = rng.uniform(0.1, 3.0, n)
        durations = rng.integers(1, 5, n)
        for z in all_patterns(n):
            ids = np.flatnonzero(z).tolist()
            values = [permutation_loss(o, w, durations)
                      for o in itertools.permutations(ids)]
            optimum = min(values)
            explicit = pair_loss(z, w, durations)
            maximum_error = max(maximum_error, abs(optimum - explicit))
            subsets += 1
            schedules += len(values)
    assert maximum_error < 1e-10
    return {"subsets_checked": subsets, "permutations_checked": schedules,
            "max_absolute_error": maximum_error}


def check_supermodularity(rng):
    n = 7
    patterns = all_patterns(n)
    weights = rng.uniform(0.1, 2, n)
    comparisons = 0
    minimum_cross_difference = math.inf
    for k in range(1, n + 1):
        values = {tuple(z): recovery_loss(z, weights, k) for z in patterns}
        for a in patterns:
            for b in patterns:
                if np.any(a > b):
                    continue
                for i in np.flatnonzero(b == 0):
                    ai, bi = a.copy(), b.copy()
                    ai[i], bi[i] = 1, 1
                    cross = (values[tuple(bi)] - values[tuple(b)]
                             - values[tuple(ai)] + values[tuple(a)])
                    minimum_cross_difference = min(minimum_cross_difference, cross)
                    comparisons += 1
    assert minimum_cross_difference > -1e-11
    return {"comparisons_checked": comparisons,
            "minimum_cross_difference": minimum_cross_difference}


def check_comonotone_lp(rng):
    n = 8
    patterns = all_patterns(n)
    Aeq = np.vstack([np.ones(len(patterns)), patterns.T])
    maximum_error = 0.0
    checks = 0
    for _ in range(8):
        p = rng.uniform(0.03, 0.8, n)
        w = rng.uniform(0.1, 3, n)
        x = rng.integers(0, 2, n)
        for k in (1, 2, 3, 5):
            f = np.array([recovery_loss(z * x, w, k) for z in patterns])
            lp = linprog(-f, A_eq=Aeq, b_eq=np.r_[1, p], bounds=(0, None),
                         method="highs")
            assert lp.success, lp.message
            nested = comonotone_expectation(x, w, p, k)
            maximum_error = max(maximum_error, abs(-lp.fun - nested))
            checks += 1
    assert maximum_error < 1e-9
    return {"full_distribution_LPs": checks, "patterns_per_LP": 2 ** n,
            "max_absolute_error": maximum_error}


def subset_moments(patterns, law):
    n = patterns.shape[1]
    result = []
    for s in patterns:
        ids = np.flatnonzero(s)
        result.append(float(law @ np.prod(patterns[:, ids], axis=1)))
    return np.asarray(result)


def check_parity():
    rows = []
    for n in range(3, 11):
        z = all_patterns(n)
        parity = z.sum(axis=1) % 2
        even = (parity == 0).astype(float) / 2 ** (n - 1)
        odd = (parity == 1).astype(float) / 2 ** (n - 1)
        me = subset_moments(z, even)
        mo = subset_moments(z, odd)
        proper = z.sum(axis=1) < n
        assert np.max(np.abs(me[proper] - mo[proper])) == 0
        f1 = np.array([recovery_loss(a, np.ones(n), 1) for a in z])
        f2 = np.array([recovery_loss(a, np.ones(n), 2) for a in z])
        assert even @ f1 == odd @ f1
        assert abs(even @ f2 - odd @ f2) == 0.25
        rows.append({"n": n, "proper_subset_moment_discrepancy": 0.0,
                     "one_reviewer_even": float(even @ f1),
                     "one_reviewer_odd": float(odd @ f1),
                     "two_reviewers_even": float(even @ f2),
                     "two_reviewers_odd": float(odd @ f2)})
    rows[0]["second_reviewer_price"] = 0.6
    rows[0]["net_capacity_gain_even"] = 2.25 - 1.5 - 0.6
    rows[0]["net_capacity_gain_odd"] = 2.25 - 1.75 - 0.6
    return rows


def exact_robust_milp(rng):
    n = 12
    w = rng.uniform(0.5, 2, n)
    p = rng.uniform(0.04, 0.25, n)
    b = rng.uniform(1, 2.5, n)
    costs = rng.integers(1, 5, n)
    budget = 13
    pairs = list(itertools.combinations(range(n), 2))
    coeff = list(-b + w * p)
    coeff += [min(w[i], w[j]) * min(p[i], p[j]) for i, j in pairs]
    nv = len(coeff)
    rows, lower, upper = [], [], []
    row = np.zeros(nv)
    row[:n] = costs
    rows.append(row); lower.append(-np.inf); upper.append(budget)
    for r, (i, j) in enumerate(pairs, n):
        row = np.zeros(nv); row[r], row[i] = 1, -1
        rows.append(row); lower.append(-np.inf); upper.append(0)
        row = np.zeros(nv); row[r], row[j] = 1, -1
        rows.append(row); lower.append(-np.inf); upper.append(0)
        row = np.zeros(nv); row[r], row[i], row[j] = 1, -1, -1
        rows.append(row); lower.append(-1); upper.append(np.inf)
    solved = milp(np.asarray(coeff), integrality=np.ones(nv),
                  bounds=Bounds(np.zeros(nv), np.ones(nv)),
                  constraints=LinearConstraint(np.asarray(rows), lower, upper),
                  options={"mip_rel_gap": 0.0})
    assert solved.success, solved.message
    best = (-math.inf, None)
    feasible = 0
    for x in all_patterns(n):
        if costs @ x <= budget:
            value = b @ x - comonotone_expectation(x, w, p, 1)
            feasible += 1
            if value > best[0]: best = (float(value), x)
    assert abs(-solved.fun - best[0]) < 1e-8
    return {"n": n, "binary_variables": nv, "feasible_portfolios_enumerated": feasible,
            "budget": budget, "optimal_value": float(-solved.fun),
            "enumerated_value": best[0], "mip_gap": float(solved.mip_gap),
            "mip_dual_bound_minimization": float(solved.mip_dual_bound),
            "chosen_projects_zero_indexed": np.flatnonzero(solved.x[:n] > .5).tolist(),
            "costs": costs.tolist(), "benefits": b.tolist(),
            "weights": w.tolist(), "marginal_reset_probabilities": p.tolist()}


def main():
    rng = np.random.default_rng(20261219)
    result = {"scope": "Exact theoretical verification on constructed instances; not empirical estimates",
              "single_reviewer_pairwise_identity": check_single_reviewer(rng),
              "unit_duration_supermodularity": check_supermodularity(rng),
              "fixed_marginal_worst_dependence": check_comonotone_lp(rng),
              "parity_information_counterexamples": check_parity(),
              "robust_portfolio_milp": exact_robust_milp(rng)}
    path = OUT / "qualification_checks.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
