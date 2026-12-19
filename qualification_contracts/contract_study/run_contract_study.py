"""Exact qualification-contract frontiers with EU27 exposure weights.

Observed inputs: the frozen 2024 Eurostat exposure weights from the archived
exposure release. Every return, review success probability, dependence
assignment, budget and cost below is an explicitly designed model input.
The 64-factor scenarios are enumerated, not sampled.
"""
from __future__ import annotations

from itertools import product
from pathlib import Path
import csv
import hashlib
import json
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "incentives"))
from priority_contract_frontier import priority_policies, optimise_frontier, full_scenario_lp

OUT = Path(__file__).resolve().parent
RESULTS = OUT / "results"
RESULTS.mkdir(exist_ok=True)


def load_inputs():
    source = ROOT / "source_data/eu27_exposure_inputs.json"
    if not source.exists():
        source = ROOT / "source/replication/CMS_Replication/eu27_extension/inputs/eu27_exposure_inputs.json"
    d = json.loads(source.read_text())
    n = len(d["country_order"])
    w = np.asarray(d["reference_weights"])
    factors = np.asarray(list(product([0, 1], repeat=6)), dtype=int)
    factor_risk = np.asarray([.06, .08, .10, .12, .14, .16])
    probs = np.prod(np.where(factors, factor_risk, 1 - factor_risk), axis=1)
    links = [(i % 6, (i // 6 + 2) % 6) for i in range(n)]
    revoked = np.column_stack([np.any(factors[:, list(set(g))], axis=1) for g in links]).astype(int)
    b = 1 - probs @ revoked
    h = .85 + .10 * (np.arange(n) % 5) / 4
    ranks = np.argsort(np.argsort(w)) / (n - 1)
    return_families = {
        "aligned": .6 + .8 * ranks,
        "permuted": .6 + .8 * ((np.arange(n) * 7) % n) / (n - 1),
        "opposed": 1.4 - .8 * ranks,
    }
    meta = {
        "observed": "2024 Eurostat AI adoption shares used only as normative service-exposure weights for equal-sized cohorts",
        "not_observed": "private returns, investment costs, factor risks, links, review success, capacity costs and programme budgets",
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "source_commit": "bc81e9e299d3527a59189cfe6c1b31d21b621044",
        "country_order": d["country_order"], "country_labels": d["country_labels"],
        "service_weights": w.tolist(), "factor_risks": factor_risk.tolist(),
        "factor_links": links, "review_success": h.tolist(),
        "states": revoked.tolist(), "state_probabilities": probs.tolist(),
        "base_qualification": b.tolist(),
        "return_families": {k: v.tolist() for k, v in return_families.items()},
        "investment_cost_rule": "I_i=1.25 R_i",
        "capacity_cost_rule": "C(K)=0.15 K, prepaid and covering the review resource",
        "budget_rule": "B=C(K)+G_min(K)+theta*(G_social(K)-G_min(K)); theta sweeps the exact implementable frontier",
        "interpretation": "conditional mechanism and algorithm verification; no national causal estimates or monetary calibration",
    }
    (RESULTS / "experiment_inputs.json").write_text(json.dumps(meta, indent=2) + "\n")
    return d, w, revoked, probs, b, h, return_families


def run():
    d, w, states, probs, b, h, families = load_inputs()
    rows = []
    examples = []
    max_error = 0.
    max_budget_error = 0.
    max_ic_error = 0.
    max_orders = 0
    mixtures = 0
    for alignment, R in families.items():
        I = 1.25 * R
        social = h * w
        finance = h * R
        grant_constant = float(np.sum(I - R * b))
        for K in [1, 3, 6, 9]:
            policies = priority_policies(states, probs, finance, social, K)
            max_orders = max(max_orders, len(policies))
            best_social = policies[0]
            best_finance = policies[-1]
            g_social = grant_constant - best_social["private_recovery"]
            g_min = grant_constant - best_finance["private_recovery"]
            for theta in [0., .1, .25, .5, .75, .9, 1.]:
                fee = .15 * K
                B = fee + g_min + theta * (g_social - g_min)
                tau = grant_constant - B + fee
                front = optimise_frontier(states, probs, finance, social, K, tau)
                lp = full_scenario_lp(states, probs, finance, social, K, tau)
                assert front["feasible"] and lp["feasible"]
                error = abs(front["social_recovery"] - lp["social_recovery"])
                y = np.asarray(front["expected_reviews"])
                qual = b + h * y
                grants = I - R * qual
                total = float(grants.sum() + fee)
                ic_residual = grants + R * qual - I
                assert np.all(grants >= -1e-10)
                assert np.all(grants <= I + 1e-10)
                assert np.all(qual <= 1 + 1e-10)
                assert total <= B + 1e-9
                max_error = max(max_error, error)
                max_budget_error = max(max_budget_error, max(total - B, 0.))
                max_ic_error = max(max_ic_error, float(np.max(np.abs(ic_residual))))
                mixtures += len(front["mixture"]) == 2
                result = {
                    "alignment": alignment, "K": K, "theta": theta,
                    "budget": B, "prepaid_capacity_cost": fee,
                    "grant_social_priority": g_social, "grant_minimum": g_min,
                    "grant_saving_available": g_social - g_min,
                    "grant_saving_pct_of_social": 100 * (g_social - g_min) / g_social,
                    "grant_expenditure": float(grants.sum()),
                    "public_qualified_service": float(w @ qual),
                    "unconstrained_social_service": float(w @ b + best_social["social_recovery"]),
                    "private_contributions": float(np.sum(I - grants)),
                    "number_priorities_enumerated": front["policies"],
                    "mixture_support": len(front["mixture"]),
                    "LP_objective_difference": error,
                    "social_priority_funds_all": B + 1e-9 >= fee + g_social,
                }
                rows.append(result)
                if theta == .5:
                    examples.append({**result, "contract": front, "grants": grants.tolist(),
                                     "qualified_probabilities": qual.tolist(), "private_returns": R.tolist()})
    assert max_error < 1e-8
    with (RESULTS / "eu27_contract_frontiers.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    (RESULTS / "eu27_contract_examples.json").write_text(json.dumps(examples, indent=2) + "\n")
    summary = {
        "projects": len(w), "enumerated_latent_scenarios": len(probs),
        "unique_revocation_sets": len(np.unique(states, axis=0)),
        "frontier_problems": len(rows), "LP_matches": len(rows),
        "max_objective_difference": max_error,
        "max_budget_violation": max_budget_error, "max_IC_residual": max_ic_error,
        "max_priorities_enumerated": max_orders, "two_priority_contracts": mixtures,
        "grant_savings_by_alignment_and_capacity": [
            {k: r[k] for k in ["alignment", "K", "grant_social_priority", "grant_minimum", "grant_saving_available", "grant_saving_pct_of_social"]}
            for r in rows if r["theta"] == .5],
        "scope": "all calculations exact for the enumerated finite probability law up to floating-point solver tolerances; mechanism inputs are not estimated",
    }
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    from plot_results import plot_frontiers
    plot_frontiers()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    run()
