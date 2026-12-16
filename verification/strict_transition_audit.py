#!/usr/bin/env python3
"""Replay retained simulation chunks with absolute financial-account checks.

This standalone audit does not alter the frozen experiment implementation.
It wraps transition calls at runtime, including planning paths, and separately
checks cumulative actual-path payments after every decision. The replay uses
the original full-world RNG shapes and chunk seeds, then compares every
reported outcome array with the retained experiment output.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time
import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT_MODEL = HERE.parents[1] / "experiments" / "eu27_extension"
ATOL = 1e-10


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_model(directory):
    sys.path.insert(0, str(directory))
    spec = importlib.util.spec_from_file_location("strictly_audited_contract_model", directory / "contract_model.py")
    model = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = model
    spec.loader.exec_module(model)
    return model


class TransitionAudit:
    def __init__(self, original):
        self.original = original
        self.calls = 0
        self.world_transitions = 0
        self.max_local_residual_ticks = 0.0
        self.max_recurrence_residual_ticks = 0.0
        self.max_reservation_excess_ticks = 0.0
        self.min_component_ticks = float("inf")

    def close(self, a, b):
        residual = float(np.max(np.abs(np.asarray(a) - np.asarray(b))))
        self.max_recurrence_residual_ticks = max(self.max_recurrence_residual_ticks, residual)
        np.testing.assert_allclose(a, b, rtol=0, atol=ATOL)

    def __call__(self, state, portfolio, cfg, programme, *draws):
        # Keep copies because the invariants concern the incoming account.
        old_free = state.budget.copy()
        old_pending = state.pending.copy()
        reserve = np.sum(np.asarray([0, 1, 2, 1], dtype=float)[portfolio], axis=1)
        new, info = self.original(state, portfolio, cfg, programme, *draws)
        payment = np.asarray(info["cash_ticks"])
        unused = reserve - payment
        release = np.asarray(info["released_ticks"])

        assert np.all(reserve <= old_free + ATOL)
        assert np.all(payment >= -ATOL)
        assert np.all(unused >= -ATOL)
        assert np.all(new.budget >= -ATOL)
        assert np.all(new.pending >= -ATOL)
        self.max_reservation_excess_ticks = max(
            self.max_reservation_excess_ticks, float(np.max(payment - reserve)))
        self.min_component_ticks = min(
            self.min_component_ticks, float(payment.min()),
            float(new.budget.min()), float(new.pending.min()))

        local = new.budget + new.pending + payment - old_free - old_pending
        self.max_local_residual_ticks = max(
            self.max_local_residual_ticks, float(np.max(np.abs(local))))
        np.testing.assert_allclose(local, 0.0, rtol=0, atol=ATOL)
        self.close(new.budget, old_free - reserve + release)
        self.close(info["unused_new_ticks"], unused)

        if programme.settlement == "locked":
            self.close(release, np.zeros_like(payment))
            self.close(new.pending, old_pending + unused)
        elif programme.settlement == "immediate":
            self.close(release, unused)
            self.close(new.pending, np.zeros_like(payment))
        else:
            self.close(release, old_pending)
            self.close(new.pending, unused)

        self.calls += 1
        self.world_transitions += len(old_free)
        return new, info


def audit_cases():
    for environment in ("nominal", "more_resets", "lower_delivery", "joint_adverse"):
        for programme in ("D_locked_c0", "M_locked_c0", "M_lag1_c0", "M_immediate_c0"):
            yield "validation", environment, programme, 0.0, 4096, 1, 0
    for environment in ("nominal", "joint_adverse"):
        for programme in ("M_immediate_c6", "M_immediate_c16"):
            yield "validation", environment, programme, 0.0, 4096, 1, 63
    for environment in ("nominal", "joint_adverse"):
        for programme in ("D_locked_c6", "M_immediate_c6"):
            yield "terminal_values", environment, programme, 2.0, 512, 3, 7


def replay(model, task, model_dir):
    stage, environment, programme_id, eta, n, stage_index, chunk = task
    base = model.load_config()
    environments = model.environments(base)
    scenario_index = list(environments).index(environment)
    programme = next(p for p in model.programmes() if p.id == programme_id)
    cfg = replace(environments[environment], slots=programme.shared_slots + programme.extra_review_slots)
    planned = replace(base, slots=cfg.slots, horizon=cfg.horizon)
    cfg.validate()
    planned.validate()

    ident = f"{environment}__{programme_id}__eta{eta:g}__nominal__rollout"
    source = model_dir / "results" / stage / (ident + ".npz")
    if not source.exists():
        raise FileNotFoundError(source)
    bank = model.core.worlds(
        np.random.default_rng(863100000 + 100000 * stage_index + 1000 * scenario_index), n, base)
    start, end = 64 * chunk, min(64 * (chunk + 1), n)
    world = bank.subset(slice(start, end))
    rng = np.random.default_rng(864100000 + 100000 * stage_index + 1000 * scenario_index + chunk)
    s = model.initial_state(world.initial, cfg, programme)
    count = len(world.initial)
    total = np.zeros(count)
    cash = np.full(count, programme.capacity_cost, dtype=float)
    effort = np.zeros(count)
    released = np.zeros(count)
    actions = np.zeros((count, 3))
    trajectory = np.zeros((cfg.horizon, count))
    max_cumulative_residual_ticks = 0.0
    for t in range(cfg.horizon):
        p = model.choose(s, t, planned, programme, eta, world.ties[t], rng, paths=8, mode="rollout")
        s, info = model.transition(s, p, cfg, programme, world.physical[t], world.reset[t], world.demand[t])
        total += info["base_reward"]
        cash += info["cash_ticks"]
        effort += info["effort"].sum(axis=1)
        released += info["released_ticks"]
        for k in range(3):
            actions[:, k] += (p == k + 1).sum(axis=1)
        trajectory[t] = info["base_reward"]
        residual = s.budget + s.pending + cash - programme.gross_budget
        max_cumulative_residual_ticks = max(max_cumulative_residual_ticks, float(np.abs(residual).max()))
        np.testing.assert_allclose(residual, 0.0, rtol=0, atol=ATOL)

    salvage = eta * np.sum(np.asarray(cfg.weights)[None, :] * s.x / 2, axis=1)
    replayed = {
        "objective": total + salvage, "qualified_service": total,
        "uniform_service": s.service.mean(axis=1), "salvage": salvage,
        "paid": cfg.tick_value * cash, "free_budget": cfg.tick_value * s.budget,
        "blocked": cfg.tick_value * s.pending, "effort": effort,
        "released": cfg.tick_value * released, "actions": actions,
        "country_service": s.service, "trajectory": trajectory,
    }
    max_replay_difference = 0.0
    with np.load(source) as retained:
        assert set(replayed) == set(retained.files)
        for key, actual in replayed.items():
            expected = retained[key][:, start:end] if key == "trajectory" else retained[key][start:end]
            np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)
            max_replay_difference = max(max_replay_difference, float(np.max(np.abs(actual - expected))))
    return {
        "stage": stage, "environment": environment, "programme": programme_id,
        "terminal_weight": eta, "chunk_index": chunk, "trajectories": count,
        "actual_path_transitions": count * cfg.horizon,
        "max_cumulative_ledger_residual_resource_units": cfg.tick_value * max_cumulative_residual_ticks,
        "max_replay_difference": max_replay_difference,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--output", type=Path, default=HERE / "strict_transition_audit.json")
    parser.add_argument("--skip-missing", action="store_true")
    args = parser.parse_args()
    directory = args.model_dir.resolve()
    protocol = json.loads((directory / "protocol.json").read_text())
    before = {name: digest(directory / name) for name in protocol["source_hashes"]}
    assert before == protocol["source_hashes"], "Frozen sources differ from the protocol"
    model = load_model(directory)
    instrumentation = TransitionAudit(model.transition)
    model.transition = instrumentation
    rows, missing = [], []
    start = time.perf_counter()
    for task in audit_cases():
        try:
            row = replay(model, task, directory)
            rows.append(row)
            print(json.dumps(row), flush=True)
        except FileNotFoundError:
            if not args.skip_missing:
                raise
            missing.append(list(task))
    after = {name: digest(directory / name) for name in protocol["source_hashes"]}
    assert before == after, "Frozen sources changed during audit"
    out = {
        "status": "passed" if not missing else "passed_available_cases_with_missing_outputs",
        "scope": "Selected retained chunks; every actual and planning transition in each replay checked with rtol=0",
        "source_hashes": before, "absolute_tick_tolerance": ATOL,
        "relative_tolerance": 0, "cases": rows, "missing_cases": missing,
        "total_replayed_trajectories": sum(r["trajectories"] for r in rows),
        "transition_calls": instrumentation.calls,
        "world_transitions_including_planning": instrumentation.world_transitions,
        "max_local_ledger_residual_resource_units": .4 * instrumentation.max_local_residual_ticks,
        "max_recurrence_residual_resource_units": .4 * instrumentation.max_recurrence_residual_ticks,
        "minimum_financial_component_resource_units": .4 * instrumentation.min_component_ticks,
        "max_payment_excess_over_reservation_resource_units": .4 * instrumentation.max_reservation_excess_ticks,
        "max_cumulative_actual_ledger_residual_resource_units": max(
            (r["max_cumulative_ledger_residual_resource_units"] for r in rows), default=0),
        "max_retained_output_replay_difference": max((r["max_replay_difference"] for r in rows), default=0),
        "elapsed_seconds": time.perf_counter() - start,
    }
    args.output.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k not in ("cases", "missing_cases")}, indent=2))


if __name__ == "__main__":
    main()
