"""Reproduce the exact settlement, terminal-value and misspecification panels.

Run with Python 3 and numpy, scipy, pandas, matplotlib installed:
    python run_experiments.py
All CSV values are computed, not transcribed from the manuscript.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import platform
import sys
from time import perf_counter

import numpy as np
import pandas as pd

import settlement_model as m


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
HAZARDS = (0.0, 0.08, 0.15, 0.22, 0.35)
DELIVERY = (0.45, 0.8, 1.2)
TERMINAL_WEIGHTS = (0.0, 0.5, 2.0)
QUANTA = (0.04, 0.02, 0.01)


def write_json(name, data):
    (RESULTS / name).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def check_original(original_path):
    if original_path is None:
        return {"original_source_comparison": "not requested",
                "retained_nominal_value": 4.04137535455831}
    spec = importlib.util.spec_from_file_location("retained_exact_fund", original_path)
    old = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = old
    spec.loader.exec_module(old)
    before = old.build_kernel(old.Config())
    after = m.build_kernel()
    ids = old.encode(m.X, m.V, m.DEMAND)
    lookup = np.full(old.N_STATES, -1, dtype=int)
    lookup[ids] = np.arange(m.N_STATES)
    max_transition_error = 0.0
    for a in range(10):
        ref = np.zeros((m.N_STATES, m.N_STATES))
        for s, os in enumerate(ids):
            for ns, p in zip(before.next_states[os, a], before.probabilities[os, a]):
                if p > 0:
                    assert lookup[ns] >= 0
                    ref[s, lookup[ns]] += p
        max_transition_error = max(max_transition_error,
                                   float(np.max(np.abs(ref - after.transition[a].toarray()))))
    result = {
        "original_source_comparison": "passed",
        "original_source_sha256": hashlib.sha256(Path(original_path).read_bytes()).hexdigest(),
        "compared_state_action_pairs": m.N_STATES * m.N_ACTIONS,
        "maximum_transition_probability_error": max_transition_error,
        "maximum_reward_error": float(np.max(np.abs(before.reward[ids] - after.reward))),
        "maximum_effort_error": float(np.max(np.abs(before.effort[ids] - after.effort))),
        "maximum_actual_payment_error": float(np.max(np.abs(before.actual_spend[ids] - after.actual_payment))),
    }
    assert max(result[k] for k in result if k.startswith("maximum_")) < 1e-12
    return result


def edge_checks():
    records = {}
    k = m.build_kernel()
    base = m.solve(k)
    assert abs(base.initial_value - 4.04137535455831) < 1e-12
    records["retained_nominal_value"] = base.initial_value
    # One period: settlement has no effect; final grants may matter for salvage.
    h1 = m.build_kernel(replace(m.Config(), horizon=1))
    for eta in TERMINAL_WEIGHTS:
        vals = [m.solve(h1, rule, terminal_weight=eta).initial_value for rule in m.RULES]
        assert np.ptp(vals) < 1e-12
        one = np.max(np.stack([h1.reward[:, a] + eta * h1.transition[a].dot(h1.terminal_engineering)
                               if a in m.FAMILIES["unrestricted"] else np.full(m.N_STATES, -np.inf)
                               for a in range(10)], axis=1)[m.INITIAL], axis=1).mean()
        # All ten actions are financially feasible; review validity is irrelevant
        # at the initial x=v=1 because a redundant review has exactly wait's value.
        assert abs(one - vals[0]) < 1e-12
    zero = m.solve(h1, terminal_weight=0)
    positive = m.solve(h1, terminal_weight=2)
    assert np.all(zero.policy[0, 0, zero.finance.budget_units, m.INITIAL] == 0)
    assert np.all((positive.policy[0, 0, positive.finance.budget_units, m.INITIAL] >= 1) &
                  (positive.policy[0, 0, positive.finance.budget_units, m.INITIAL] <= 6))
    records["one_period_zero_terminal_actions"] = zero.policy[0, 0, zero.finance.budget_units, m.INITIAL].tolist()
    records["one_period_positive_terminal_actions"] = positive.policy[0, 0, positive.finance.budget_units, m.INITIAL].tolist()
    # A full additional settlement period cannot release funds before an H=2
    # decision; its value must therefore equal retention to the horizon.
    h2 = m.build_kernel(replace(m.Config(), horizon=2))
    for eta in TERMINAL_WEIGHTS:
        assert abs(m.solve(h2, "locked", terminal_weight=eta).initial_value -
                   m.solve(h2, "one_period_lag", terminal_weight=eta).initial_value) < 1e-12
    records["one_period_settlement_invariance"] = True
    records["two_period_locked_lag_equivalence"] = True
    return records


def mechanism_grid():
    rows = []
    start = perf_counter()
    for delivery in DELIVERY:
        for hazard in HAZARDS:
            cfg = replace(m.Config(), delivery=delivery, reset_probability=hazard)
            kernel = m.build_kernel(cfg)
            for eta in TERMINAL_WEIGHTS:
                for family in m.FAMILIES:
                    for rule in m.RULES:
                        sol = m.solve(kernel, rule, family=family, terminal_weight=eta)
                        summary = m.evaluate(sol)
                        rows.append({"delivery": delivery, "reset_probability": hazard,
                                     "terminal_weight": eta, "family": family, "settlement": rule,
                                     "cash_quantum": 0.04, "bellman_value": sol.initial_value,
                                     "solve_seconds": sol.solve_seconds, **summary})
            print(f"Mechanism grid: delivery={delivery:g}, hazard={hazard:g}, {len(rows)} rows", flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(RESULTS / "mechanism_grid.csv", index=False, float_format="%.15g")
    # Assertions concern structural risks, not arbitrary regression snapshots.
    index = ["delivery", "reset_probability", "terminal_weight", "family"]
    pivot = frame.pivot(index=index, columns="settlement", values="objective")
    assert (pivot.prompt + 1e-11 >= pivot.one_period_lag).all()
    assert (pivot.one_period_lag + 1e-11 >= pivot.locked).all()
    direct = pivot.reset_index().query("family == 'direct_only'")
    assert np.max(np.abs(direct.prompt - direct.locked)) < 1e-12
    families = frame.pivot(index=["delivery", "reset_probability", "terminal_weight", "settlement"],
                           columns="family", values="objective")
    assert (families.unrestricted + 1e-11 >= families.direct_only).all()
    assert (families.unrestricted + 1e-11 >= families.matching_only).all()
    for _, g in frame.groupby(["delivery", "reset_probability", "family", "settlement"]):
        assert np.min(np.diff(g.sort_values("terminal_weight").objective)) > -1e-11
    differences = (families.matching_only - families.direct_only).rename("matching_minus_direct").reset_index()
    differences.to_csv(RESULTS / "programme_value_differences.csv", index=False, float_format="%.15g")
    by_rule = differences.pivot(index=["delivery", "reset_probability", "terminal_weight"],
                                columns="settlement", values="matching_minus_direct")
    reversal = (by_rule.locked < -1e-10) & (by_rule.prompt > 1e-10)
    write_json("mechanism_checks.json", {
        "conditions": len(frame), "independent_transition_sums": True,
        "faster_settlement_value_monotonicity": True,
        "direct_only_settlement_invariance": True,
        "unrestricted_family_dominance": True,
        "terminal_coefficient_value_monotonicity": True,
        "largest_bellman_occupancy_discrepancy": float(np.max(np.abs(frame.bellman_value-frame.objective))),
        "largest_probability_mass_error": float(frame.max_mass_error.max()),
        "largest_accounting_error": float(frame.max_account_error.max()),
        "locked_to_prompt_matching_ranking_reversals": int(reversal.sum()),
        "number_of_parameter_combinations": len(by_rule),
        "elapsed_seconds": perf_counter() - start,
    })
    return frame


def nominal_table(frame):
    selected = frame.query("delivery == 0.8 and reset_probability == 0.08")
    selected.to_csv(RESULTS / "nominal_settlement_terminal.csv", index=False, float_format="%.15g")
    traces = []
    kernel = m.build_kernel()
    for eta in TERMINAL_WEIGHTS:
        for rule in m.RULES:
            sol = m.solve(kernel, rule, terminal_weight=eta)
            summary = m.evaluate(sol, detailed=True)
            traces.extend({"terminal_weight": eta, "settlement": rule, **p} for p in summary["periods"])
    pd.DataFrame(traces).to_csv(RESULTS / "nominal_period_accounts.csv", index=False, float_format="%.15g")


def model_cases():
    return {
        "nominal": m.Config(),
        "more_resets": replace(m.Config(), reset_probability=0.22),
        "joint_adverse": replace(m.Config(), delivery=0.45, effort_cost=1.6,
                                 spillover=0.05, reset_probability=0.22),
    }


def mismatch_panel():
    kernels = {name: m.build_kernel(cfg) for name, cfg in model_cases().items()}
    rows, selections = [], []
    for eta in TERMINAL_WEIGHTS:
        for family in m.FAMILIES:
            for rule in m.RULES:
                solutions = {name: m.solve(kernel, rule, family=family, terminal_weight=eta)
                             for name, kernel in kernels.items()}
                oracle = {name: sol.initial_value for name, sol in solutions.items()}
                matrix = np.zeros((3, 3))
                for i, (planning, sol) in enumerate(solutions.items()):
                    for j, (actual, kernel) in enumerate(kernels.items()):
                        metrics = m.evaluate(sol, kernel)
                        gap = oracle[actual] - metrics["objective"]
                        assert gap > -1e-11
                        matrix[i, j] = gap
                        rows.append({"terminal_weight": eta, "family": family, "settlement": rule,
                                     "planning_model": planning, "actual_model": actual,
                                     "actual_model_optimum": oracle[actual], "regret": max(0.0, gap),
                                     **metrics})
                worst = matrix.max(axis=1)
                chosen = int(np.argmin(worst))
                selections.append({"terminal_weight": eta, "family": family, "settlement": rule,
                                   "selected_planning_model": list(solutions)[chosen],
                                   "selected_worst_regret": worst[chosen],
                                   "nominal_worst_regret": worst[0],
                                   "more_resets_worst_regret": worst[1],
                                   "joint_adverse_worst_regret": worst[2],
                                   "candidate_policies": 3, "evaluation_models": 3})
    pd.DataFrame(rows).to_csv(RESULTS / "model_misspecification.csv", index=False, float_format="%.15g")
    pd.DataFrame(selections).to_csv(RESULTS / "finite_policy_minimax_regret.csv", index=False, float_format="%.15g")
    print(f"Model-misspecification panel: {len(rows)} exact policy evaluations", flush=True)


def mesh_panel():
    rows = []
    for name in ("nominal", "joint_adverse"):
        kernel = m.build_kernel(model_cases()[name])
        for eta in (0.0, 2.0):
            for family in m.FAMILIES:
                for rule in m.RULES:
                    released_vintages = {"locked": 0, "one_period_lag": 4, "prompt": 5}[rule]
                    for delta in QUANTA:
                        lower = m.solve(kernel, rule, delta, family, eta)
                        lower_eval = m.evaluate(lower)
                        if released_vintages:
                            upper = m.solve(kernel, rule, delta, family, eta,
                                            extra_budget_units=released_vintages)
                            # The same rounded-cost model at a larger initial
                            # reserve bounds the undiscretised cash model.
                            upper_value = upper.initial_value
                        else:
                            upper_value = lower.initial_value
                        assert upper_value >= lower.initial_value - 1e-11
                        rows.append({"model": name, "terminal_weight": eta, "family": family,
                                     "settlement": rule, "cash_quantum": delta,
                                     "rounded_model_lower_value": lower.initial_value,
                                     "continuous_cash_upper_value": upper_value,
                                     "bracket_width": upper_value - lower.initial_value,
                                     "budget_topup_units": released_vintages,
                                     "budget_topup_resource": released_vintages * delta,
                                     "qualified_service": lower_eval["qualified_service"],
                                     "actual_cash": lower_eval["actual_cash"],
                                     "expected_rounding_withholding": lower_eval["numerical_withholding"],
                                     "solve_seconds": lower.solve_seconds})
                print(f"Mesh panel: model={name}, eta={eta:g}, family={family}, {len(rows)} rows", flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(RESULTS / "cash_mesh_brackets.csv", index=False, float_format="%.15g")
    for _, g in frame.groupby(["model", "terminal_weight", "family", "settlement"]):
        vals = g.sort_values("cash_quantum", ascending=False).rounded_model_lower_value.to_numpy()
        assert np.min(np.diff(vals)) >= -1e-11
        assert g.rounded_model_lower_value.max() <= g.continuous_cash_upper_value.min() + 1e-11
    write_json("cash_mesh_checks.json", {
        "rows": len(frame), "nested_mesh_value_monotonicity": True,
        "intersecting_continuous_value_brackets": True,
        "coarsest_quantum": 0.04, "finest_quantum": 0.01,
        "finest_maximum_bracket_width": float(frame.query("cash_quantum == 0.01").bracket_width.max()),
        "rational_payment_ceiling": True,
        "rounding_withholding_bound_per_path": "T*cash_quantum; exact unused-liability release is delayed by specified settlement rule",
        "continuous_cash_bracket": "V_delta(B)<=V_cont(B)<=V_delta(B+max(0,T-1-lag)*delta), locked case uses zero top-up",
        "numerical_value_allowance": 1e-10,
    })


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--original-reference", type=Path)
    args = parser.parse_args()
    RESULTS.mkdir(exist_ok=True)
    started = perf_counter()
    write_json("protocol.json", {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "base_model": asdict(m.Config()), "cash_quantum": 0.04,
        "hazard_grid": HAZARDS, "delivery_grid": DELIVERY,
        "terminal_weight_grid": TERMINAL_WEIGHTS, "families": list(m.FAMILIES),
        "settlement_rules": {
            "locked": "Unused matching reserve is never released within the horizon.",
            "prompt": "Unused matching reserve is released at end of allocation period, spendable at the next decision.",
            "one_period_lag": "Unused matching reserve is released at end of the following period, spendable two decisions after allocation.",
        },
        "terminal_value": "eta * sum_i base_weight_i * x_i(T)/2; not an estimated market value",
        "budget_account": "Worst liability reserved before contribution is known. Budget charge is delta*ceil(actual_cash/delta), computed with rational arithmetic; actual cash is separately reported.",
        "initial_state": "x_i=v_i=1, initial exposure regime uniform, no pending settlements",
        "state_space": "375 physical/qualification/exposure states with x_i>=1; financial state includes free reserve and any pending one-period refund",
        "approximation": "No Monte Carlo; stochastic branches are integrated in float64. Cash settlement is conservative on a declared mesh.",
        "mesh_refinement": QUANTA,
        "misspecification_models": {k: asdict(v) for k, v in model_cases().items()},
        "policy_selection": "For each fixed institutional rule/family/terminal objective, three exact planning-model policies are evaluated under three constant-parameter environments; minimise their maximum exact regret.",
        "independence": "No fitting or sampled validation is used in this exact finite-state experiment.",
        "runtime_environment": {"python": sys.version, "platform": platform.platform(), "numpy": np.__version__},
    })
    baseline = edge_checks()
    baseline.update(check_original(args.original_reference))
    write_json("baseline_checks.json", baseline)
    grid = mechanism_grid()
    nominal_table(grid)
    mismatch_panel()
    mesh_panel()
    write_json("completion.json", {
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": perf_counter()-started,
        "source_sha256": {name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
                          for name in ("settlement_model.py", "run_experiments.py")},
        "all_checks_passed": True,
    })
    print(json.dumps({"completed": True, "elapsed_seconds": perf_counter()-started}), flush=True)


if __name__ == "__main__":
    main()
