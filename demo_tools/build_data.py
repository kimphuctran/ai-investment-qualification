#!/usr/bin/env python3
"""Export the verified qualification-contract results for the browser companion.

This adapter copies retained observations and computed results. It neither
refits parameters nor runs an interpolation or a new policy optimization.
"""
from __future__ import annotations

import argparse
import csv
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import shutil


HERE = Path(__file__).resolve().parent
CODE_COMMIT = "42f700041305bd524870d06131e3e1e480e416ff"
REPOSITORY = "https://github.com/kimphuctran/ai-investment-qualification"
SOURCE_PATHS = {
    "frontiers": "contract_study/results/eu27_contract_frontiers.csv",
    "recovery": "contract_study/results/recovery_service_paths.csv",
    "countries": "source_data/exposure_weights_2024.csv",
    "commitment": "incentives/commitment_example_verification.json",
    "recovery_summary": "contract_study/results/recovery_summary.json",
    "frontier_summary": "contract_study/results/summary.json",
}
TEXT_FIELDS = {"alignment", "country_code", "country"}
INTEGER_FIELDS = {"K", "period", "number_priorities_enumerated", "mixture_support"}
BOOLEAN_FIELDS = {"social_priority_funds_all"}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def typed_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for key, value in row.items():
            if key in TEXT_FIELDS:
                continue
            if key in BOOLEAN_FIELDS:
                if value not in {"True", "False"}:
                    raise ValueError(f"Invalid Boolean {key}: {value!r}")
                row[key] = value == "True"
            elif key in INTEGER_FIELDS:
                row[key] = int(value)
            else:
                row[key] = float(value)
    return rows


def number(value):
    return float(Fraction(value)) if isinstance(value, str) else value


def numeric_example(row: dict) -> dict:
    return {k: [number(v) for v in x] if isinstance(x, list) else number(x)
            for k, x in row.items()}


def default_replication_root() -> Path:
    return HERE.parent / "qualification_contracts"


def build(replication: Path, output: Path) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    sources = []
    for role, relative in SOURCE_PATHS.items():
        source = replication / relative
        if not source.is_file():
            raise FileNotFoundError(source)
        sources.append({
            "role": role, "repository_path": "qualification_contracts/" + relative,
            "sha256": sha256(source),
            "url": f"{REPOSITORY}/blob/{CODE_COMMIT}/qualification_contracts/{relative}",
            "download": source.name if source.suffix == ".csv" else None,
        })
        if source.suffix == ".csv":
            shutil.copyfile(source, output / source.name)

    exact = json.loads((replication / SOURCE_PATHS["commitment"]).read_text())
    recovery_summary = json.loads((replication / SOURCE_PATHS["recovery_summary"]).read_text())
    frontier_summary = json.loads((replication / SOURCE_PATHS["frontier_summary"]).read_text())
    commitment = {
        "scope": "Exact two-project contract illustration",
        "parameters": {k: [number(v) for v in x] if isinstance(x, list) else number(x)
                       for k, x in exact["parameters"].items()},
        "discretionary_service_bound": exact["discretionary_entry_relaxation_LP"]["maximum_public_service"],
        "epsilon": {"minimum_exclusive": 0, "maximum_exclusive": 0.25, "default": 0.05},
        "formulas": {
            "priority_probability_1": "0.5 - 2*epsilon",
            "grant_1": "0.25 + 2*epsilon",
            "grant_2": "0.75 - 2*epsilon",
            "qualified_probability_1": "0.75 - epsilon",
            "qualified_probability_2": "0.75 + epsilon",
            "private_surplus_each": "epsilon",
            "public_service": "2.25 - epsilon",
        },
        "examples": [numeric_example(x) for x in exact["strict_commitment_examples"]],
        "partial_enforcement_checks": [numeric_example(x) for x in exact["partial_enforcement_checks"]],
        "qualification_loss": "Both projects lose qualification together with probability one half.",
        "review": "One successful review restores one project; the lottery applies when both require review.",
        "comparison": "The discretionary value of 2 is an upper bound allowing portfolio adjustment and correlated entry under the same grant envelope of 1.",
        "units": "Service is the two-project weighted service index; financial quantities are model units.",
    }
    data = {
        "meta": {
            "schema_version": 1,
            "title": "AI investment and commitment",
            "author": "Kim Phuc Tran",
            "repository": REPOSITORY,
            "code_commit": CODE_COMMIT,
            "code_version": "2.0.0",
            "observation_source": {
                "provider": "Eurostat", "dataset": "isoc_eb_ai",
                "url": "https://doi.org/10.2908/ISOC_EB_AI",
                "observation_year": 2024, "enterprise_size": "10–49 persons employed",
                "indicator": "Enterprises using at least one artificial intelligence technology",
                "unit": "Percent of enterprises",
                "coverage": "EU27; NACE Rev. 2 sections C–J and L–N and group 95.1",
                "retrieval_date_in_retained_source": "2026-11-18",
                "normalization": "service_weight = adoption_2024_percent / 324.91",
                "interpretation": "Observed adoption proportions supply equal-cohort exposure priorities. They do not measure national investment returns or qualification risk.",
            },
            "grid": {
                "alignments": ["aligned", "permuted", "opposed"],
                "review_capacities": [1, 3, 6, 9],
                "funding_positions": [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1],
                "funding_position_name": "eta",
                "funding_position_source_field": "theta",
                "funding_position_rule": "budget = 0.15*K + grant_minimum + theta*(grant_social_priority - grant_minimum)",
                "funding_position_endpoints": {
                    "0": "Minimum aggregate grant supporting participation",
                    "1": "Minimum grant retaining public-service priority",
                },
                "alignment_definition": "Aligned and opposed returns are assigned in increasing and decreasing order of exposure-weight rank. Permuted returns follow a fixed permutation. Heterogeneous review success also affects the priority scores.",
                "interaction": "Controls select saved exact calculations. The adapter does not interpolate between scenarios.",
            },
            "units": {
                "budget": "Model financial units, including prepaid review capacity",
                "grant_expenditure": "Model financial units",
                "private_contributions": "Model financial units",
                "prepaid_capacity_cost": "Model financial units",
                "public_qualified_service": "Exposure-weighted expected qualification, on a 0–1 scale",
                "recovery_qualified_service": "Exposure-weighted expected qualification, on a 0–1 scale",
                "K": "Simultaneous review slots",
                "theta": "Funding position between the two calculated grant endpoints, on a 0–1 scale",
                "adoption_2024_percent": "Percent of enterprises",
                "service_weight": "Share of normalized exposure weights, on a 0–1 scale",
            },
            "model_inputs": "Investment costs, private returns, review success, qualification-loss processes and capacity costs are specified experimental inputs.",
            "frontier": {"investment_cost_rule": "I_i = 1.25 R_i", "capacity_cost_rule": "C(K) = 0.15 K", "projects": 27, "finite_states": 64},
            "recovery": {
                "periods": recovery_summary["H"], "review_capacity": recovery_summary["K"],
                "contracts": recovery_summary["contracts"],
                "scenario": "One initial correlated qualification loss, no further loss during nine periods, and perfect unit-duration reviews. Each curve uses its own full grant and capacity budget.",
                "interpretation": "Conditional recovery paths under the specified contracts.",
            },
            "verification": {"frontier_cases": frontier_summary["frontier_problems"],
                              "frontier_lp_matches": frontier_summary["LP_matches"],
                              "maximum_frontier_lp_difference": frontier_summary["max_objective_difference"],
                              "recovery_lp_comparisons": recovery_summary["LP_comparisons"],
                              "maximum_recovery_lp_difference": recovery_summary["maximum_objective_error"]},
            "sources": sources,
        },
        "frontiers": typed_csv(replication / SOURCE_PATHS["frontiers"]),
        "recovery": typed_csv(replication / SOURCE_PATHS["recovery"]),
        "countries": typed_csv(replication / SOURCE_PATHS["countries"]),
        "commitment": commitment,
    }
    payload = json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    (output / "research-data.json").write_text(payload, encoding="utf-8")
    (output / "research-data.js").write_text("window.RESEARCH_DATA = " + payload.rstrip() + ";\n", encoding="utf-8")
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replication-root", type=Path, default=default_replication_root())
    parser.add_argument("--output-dir", type=Path, default=HERE.parent / "docs/data")
    args = parser.parse_args()
    data = build(args.replication_root.resolve(), args.output_dir.resolve())
    print(json.dumps({"output": str(args.output_dir.resolve()), "frontiers": len(data["frontiers"]),
                      "recovery": len(data["recovery"]), "countries": len(data["countries"])}))


if __name__ == "__main__":
    main()
