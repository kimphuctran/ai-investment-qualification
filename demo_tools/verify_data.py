#!/usr/bin/env python3
"""Verify the browser data against the retained source and contract identities."""
from __future__ import annotations

import argparse
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path

from build_data import CODE_COMMIT, HERE, SOURCE_PATHS, default_replication_root, typed_csv


def close(a: float, b: float, tol: float = 1e-10) -> None:
    assert math.isclose(a, b, rel_tol=tol, abs_tol=tol), (a, b)


def verify(source: Path, exported: Path) -> dict:
    data = json.loads((exported / "research-data.json").read_text())
    js = (exported / "research-data.js").read_text()
    assert js.startswith("window.RESEARCH_DATA = ") and js.endswith(";\n")
    assert json.loads(js.removeprefix("window.RESEARCH_DATA = ").removesuffix(";\n")) == data
    assert data["meta"]["code_commit"] == CODE_COMMIT
    for role in ["frontiers", "recovery", "countries"]:
        original = source / SOURCE_PATHS[role]
        downloaded = exported / original.name
        assert downloaded.read_bytes() == original.read_bytes(), role
        assert data[role] == typed_csv(original), role
    for item in data["meta"]["sources"]:
        relative = item["repository_path"].removeprefix("qualification_contracts/")
        assert hashlib.sha256((source / relative).read_bytes()).hexdigest() == item["sha256"]

    frontiers = data["frontiers"]
    assert len(frontiers) == 84
    unique = {(r["alignment"], r["K"], r["theta"]) for r in frontiers}
    assert len(unique) == 84
    for row in frontiers:
        assert isinstance(row["social_priority_funds_all"], bool)
        close(row["prepaid_capacity_cost"], 0.15 * row["K"])
        close(row["budget"], row["prepaid_capacity_cost"] + row["grant_minimum"]
              + row["theta"] * (row["grant_social_priority"] - row["grant_minimum"]))
        close(row["grant_saving_available"], row["grant_social_priority"] - row["grant_minimum"])
        close(row["grant_expenditure"] + row["private_contributions"], 33.75)
        assert row["grant_expenditure"] + row["prepaid_capacity_cost"] <= row["budget"] + 1e-9
        assert 0 <= row["public_qualified_service"] <= row["unconstrained_social_service"] + 1e-10 <= 1 + 1e-10
        assert row["LP_objective_difference"] < 1e-8
        if row["theta"] == 1:
            close(row["public_qualified_service"], row["unconstrained_social_service"])
    for alignment in data["meta"]["grid"]["alignments"]:
        for capacity in data["meta"]["grid"]["review_capacities"]:
            series = sorted((r for r in frontiers if r["alignment"] == alignment and r["K"] == capacity), key=lambda r: r["theta"])
            assert [r["theta"] for r in series] == data["meta"]["grid"]["funding_positions"]
            for a, b in zip(series, series[1:]):
                assert a["budget"] <= b["budget"] + 1e-10
                assert a["public_qualified_service"] <= b["public_qualified_service"] + 1e-10

    countries = data["countries"]
    assert len(countries) == len({r["country_code"] for r in countries}) == 27
    close(sum(r["adoption_2024_percent"] for r in countries), 324.91)
    close(sum(r["service_weight"] for r in countries), 1)
    for r in countries:
        close(r["service_weight"], r["adoption_2024_percent"] / 324.91)

    recovery = data["recovery"]
    assert len(recovery) == 27
    for summary in data["meta"]["recovery"]["contracts"]:
        rows = sorted((r for r in recovery if r["theta"] == summary["theta"]), key=lambda r: r["period"])
        assert [r["period"] for r in rows] == list(range(1, 10))
        close(sum(r["qualified_service"] for r in rows), summary["cumulative_public_service"])
        for row in rows:
            close(row["budget"], summary["budget"])
            assert 0 <= row["qualified_service"] <= 1 + 1e-10
        for a, b in zip(rows, rows[1:]):
            assert a["qualified_service"] <= b["qualified_service"] + 1e-10

    exact = json.loads((source / SOURCE_PATHS["commitment"]).read_text())
    for row in exact["strict_commitment_examples"]:
        eps = Fraction(row["epsilon"])
        g1, g2 = Fraction(1, 4) + 2 * eps, Fraction(3, 4) - 2 * eps
        q1, q2 = Fraction(3, 4) - eps, Fraction(3, 4) + eps
        assert g1 + g2 == 1
        assert g1 + q1 - 1 == eps
        assert g2 + 3 * q2 - 3 == eps
        assert 2 * q1 + q2 == Fraction(row["public_service"])
        assert [g1, g2] == [Fraction(x) for x in row["grants"]]
        assert [q1, q2] == [Fraction(x) for x in row["qualified_probabilities"]]
        assert 2 * q1 + q2 > 2
    for row in exact["partial_enforcement_checks"]:
        assert Fraction(row["minimum_grant"]) == Fraction(3, 2) - Fraction(row["rho"])

    return {"status": "passed", "source_checksums": len(data["meta"]["sources"]),
            "byte_identical_csv_downloads": 3, "frontier_cases": len(frontiers),
            "country_observations": len(countries), "recovery_points": len(recovery),
            "exact_commitment_examples": len(exact["strict_commitment_examples"]),
            "json_and_javascript_identical": True, "financial_and_participation_identities": "passed"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replication-root", type=Path, default=default_replication_root())
    parser.add_argument("--data-dir", type=Path, default=HERE.parent / "docs/data")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    report = verify(args.replication_root.resolve(), args.data_dir.resolve())
    output = json.dumps(report, indent=2) + "\n"
    print(output, end="")
    if args.report:
        args.report.write_text(output)


if __name__ == "__main__":
    main()
