"""Validate the new portfolio dispatcher against independent exact Bellman values.

Policy choices never receive the oracle values. Bellman residuals are computed
after a choice solely to measure its total expected loss with reduced variance.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from time import perf_counter
import numpy as np
import pandas as pd

import settlement_model as m

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


def load_dispatcher(directory):
    sys.path.insert(0, str(directory))
    spec = importlib.util.spec_from_file_location("checked_contract_dispatcher", directory / "contract_model.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def core_config(dispatcher, cfg):
    c = dispatcher.core.Config(tuple(cfg.weights), m.COUNTRIES, horizon=cfg.horizon,
                               slots=1, beta=cfg.beta, effort_cost=cfg.effort_cost,
                               total_spillover=2 * cfg.spillover, theta_scale=cfg.theta_scale,
                               delivery=cfg.delivery, reset_probability=cfg.reset_probability,
                               persistence=cfg.persistence, tick_value=cfg.grant,
                               grant=cfg.grant, match=cfg.match, floor=cfg.horizon / 2,
                               name="exact_dispatcher_validation")
    c.validate()
    return c


def programme(dispatcher, family):
    capital = {"unrestricted": "mixed", "direct_only": "direct", "matching_only": "match"}[family]
    return dispatcher.Programme("three_cohort_validation", capital=capital, settlement="locked",
                                shared_slots=1, gross_budget=6.0)


def action_codes(portfolios):
    assert np.all(np.count_nonzero(portfolios, axis=1) <= 1)
    target = np.argmax(portfolios != 0, axis=1)
    kind = portfolios[np.arange(len(portfolios)), target]
    return np.where(kind == 0, 0, target + 1 + 3 * (kind - 1)).astype(int)


def check_terminal_candidates(d, kernel, cfg, family, eta, solved):
    ids = np.tile(np.arange(m.N_STATES), 7)
    budgets = np.repeat(np.arange(7, dtype=float), m.N_STATES)
    s = d.State(m.X[ids], m.V[ids], np.zeros((len(ids), 3)), m.DEMAND[ids], budgets,
                np.zeros(len(ids)))
    prog = programme(d, family)
    ties = np.random.default_rng(202612161871).random((len(ids), 10))
    portfolios, reported = d.terminal_choice(s, cfg, prog, eta, ties)
    a = action_codes(portfolios)
    exact_for_choice = np.zeros(len(ids))
    for action in np.unique(a):
        take = a == action
        exact_for_choice[take] = kernel.reward[ids[take], action] + eta * kernel.transition[action].dot(kernel.terminal_engineering)[ids[take]]
    discrepancy = float(np.max(np.abs(reported - exact_for_choice)))
    assert discrepancy < 1e-12
    optimum = solved.values_by_remaining[1, 0, budgets.astype(int), ids]
    gap = np.maximum(0, optimum - reported)
    if eta == 0:
        assert np.max(gap) < 1e-12
    return {"terminal_state_budget_pairs": len(ids),
            "max_supplied_portfolio_expectation_error": discrepancy,
            "max_terminal_menu_gap": float(np.max(gap)),
            "terminal_pairs_with_positive_menu_gap": int(np.count_nonzero(gap > 1e-12))}


def simulate_case(d, true_cfg, plan_cfg, kernel, solution, family, eta, world, seed):
    cfg = core_config(d, true_cfg)
    planned = core_config(d, plan_cfg)
    prog = programme(d, family)
    s = d.initial_state(world.initial, cfg, prog)
    n = len(world.initial)
    rng = np.random.default_rng(seed)
    value = solution.values_by_remaining
    residuals = np.zeros((cfg.horizon, n))
    outcome = np.zeros(n)
    actual_cash = np.zeros(n)
    minimum_residual = 0.0
    begin = perf_counter()
    for t in range(cfg.horizon):
        p = d.choose(s, t, planned, prog, eta, world.ties[t], rng, paths=8, mode="rollout")
        a = action_codes(p)
        state_ids = m.encode(s.x, s.v, s.demand).astype(int)
        b = np.rint(s.budget).astype(int)
        assert np.max(np.abs(b - s.budget)) < 1e-12
        rem = cfg.horizon - t
        q = np.zeros(n)
        for action in np.unique(a):
            take = a == action
            expectation = kernel.transition[action].dot(value[rem-1, 0].T).T
            q[take] = kernel.reward[state_ids[take], action] + expectation[
                b[take] - m.RESERVE_TICKS[action], state_ids[take]]
        current_gap = value[rem, 0, b, state_ids] - q
        minimum_residual = min(minimum_residual, float(current_gap.min()))
        if current_gap.min() < -1e-11:
            raise AssertionError("Chosen action exceeds exact Bellman optimum")
        residuals[t] = np.maximum(0, current_gap)
        s, info = d.transition(s, p, cfg, prog, world.physical[t], world.reset[t], world.demand[t])
        outcome += info["base_reward"]
        actual_cash += info["actual_country"].sum(axis=1)
    outcome += eta * ((s.x / 2) @ np.asarray(cfg.weights))
    gap = residuals.sum(axis=0)
    mean_gap = float(gap.mean())
    se_gap = float(gap.std(ddof=1) / np.sqrt(n))
    direct_mean = float(outcome.mean())
    direct_se = float(outcome.std(ddof=1) / np.sqrt(n))
    summary = {"episodes": n, "exact_optimum": solution.initial_value,
               "estimated_gap": mean_gap, "gap_mc_se": se_gap,
               "gap_percent_of_optimum": 100 * mean_gap / solution.initial_value,
               "estimated_policy_value_via_gap": solution.initial_value - mean_gap,
               "realised_objective_mean": direct_mean, "realised_objective_mc_se": direct_se,
               "actual_cash_mean": float(actual_cash.mean()),
               "terminal_residual_mean": float(residuals[-1].mean()),
               "minimum_unclipped_bellman_residual": minimum_residual,
               "run_seconds": perf_counter()-begin}
    return summary, {"bellman_gap": gap, "objective": outcome,
                     "actual_cash": actual_cash, "residuals_by_period": residuals}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dispatcher-dir", type=Path, default=ROOT / "validation_reference")
    p.add_argument("--episodes", type=int, default=4096)
    args = p.parse_args()
    RESULTS.mkdir(exist_ok=True)
    d = load_dispatcher(args.dispatcher_dir)
    source_paths = [args.dispatcher_dir / "contract_model.py", args.dispatcher_dir / "fund_core.py"]
    before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths}
    base = m.Config()
    cases = {"nominal": base, "joint_adverse": replace(base, delivery=0.45, effort_cost=1.6,
                                                         spillover=0.05, reset_probability=0.22)}
    world_seed, plan_seed = 202612160371, 202612160472
    world = d.core.worlds(np.random.default_rng(world_seed), args.episodes, core_config(d, base))
    summaries, terminal_checks, arrays = [], [], {}
    for name, cfg in cases.items():
        kernel = m.build_kernel(cfg)
        for family in m.FAMILIES:
            for eta in (0.0, 2.0):
                exact = m.solve(kernel, "locked", 0.4, family, eta, retain_values=True)
                check = check_terminal_candidates(d, kernel, core_config(d, cfg), family, eta, exact)
                terminal_checks.append({"model": name, "family": family, "terminal_weight": eta, **check})
                for planning in (["correct", "nominal_misspecified"] if name == "joint_adverse" and family == "unrestricted" else ["correct"]):
                    plan_cfg = cfg if planning == "correct" else base
                    result, outcomes = simulate_case(d, cfg, plan_cfg, kernel, exact, family, eta, world, plan_seed)
                    ident = f"{name}_{family}_eta{eta:g}_{planning}"
                    summaries.append({"model": name, "family": family, "terminal_weight": eta,
                                      "planning": planning, **result})
                    arrays.update({ident+"__"+key: val for key, val in outcomes.items()})
                    print(f"Dispatcher validation {ident}: gap={result['estimated_gap']:.6g}, SE={result['gap_mc_se']:.3g}, {result['run_seconds']:.2f}s", flush=True)
    after = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths}
    assert before == after, "Dispatcher source changed during validation"
    pd.DataFrame(summaries).to_csv(RESULTS / "dispatcher_exact_validation.csv", index=False, float_format="%.15g")
    pd.DataFrame(terminal_checks).to_csv(RESULTS / "dispatcher_terminal_checks.csv", index=False, float_format="%.15g")
    np.savez_compressed(RESULTS / "dispatcher_validation_outcomes.npz", **arrays)
    protocol = {"source_sha256": before, "episodes_per_cell": args.episodes,
                "cells": len(summaries), "world_seed": world_seed, "planning_seed": plan_seed,
                "planning_paths": 8, "settlement": "locked", "horizon": 6, "initial_budget_ticks": 6,
                "oracle": "Independent finite-state backward induction, exact original integer-tick budget",
                "gap_estimator": "Mean trajectory sum of exact Bellman residuals; reported uncertainty is its Monte Carlo standard error",
                "no_oracle_leakage": "Dispatcher chooses first; oracle action values are evaluated afterwards solely for the diagnostic",
                "terminal_expectation_checked_for_each_family_and_model": True,
                "terminal_exactness_claim": "eta=0 only; eta=2 menu is explicitly assessed against complete terminal enumeration",
                "all_checks_passed": True}
    (RESULTS / "dispatcher_validation_protocol.json").write_text(json.dumps(protocol, indent=2)+"\n")


if __name__ == "__main__":
    main()
