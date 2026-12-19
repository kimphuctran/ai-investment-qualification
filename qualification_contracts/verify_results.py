"""Check that a reproduction contains complete, certified principal results."""
from pathlib import Path
import json
import math
import csv

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "contract_study" / "results"


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def read(name):
    return json.loads((RESULTS / name).read_text())


def main():
    frontier = read("summary.json")
    portfolio = read("portfolio_selection_summary.json")
    recovery = read("recovery_summary.json")
    require(frontier["projects"] == 27, "Expected the complete 27-cohort design")
    require(frontier["frontier_problems"] == frontier["LP_matches"] == 84,
            "Incomplete fixed-portfolio comparisons")
    for key in ("max_objective_difference", "max_budget_violation", "max_IC_residual"):
        value = frontier[key]
        require(math.isfinite(value) and abs(value) <= 1e-9,
                f"Fixed-portfolio numerical check failed: {key}={value}")
    require(portfolio["cases"] == portfolio["certified_cases"] == 15,
            "Portfolio reproduction is incomplete: all 15 cases require an optimality certificate")
    require(portfolio["maximum_mip_gap"] <= 1e-9,
            "Portfolio optimality gap exceeds the reproduction tolerance")
    require(portfolio["maximum_reimplementation_error"] <= 1e-9,
            "Portfolio priority reimplementation does not match the optimization result")
    require(recovery["H"] == 9 and recovery["K"] == 3 and recovery["LP_comparisons"] == 3,
            "Incomplete recovery design")
    require(recovery["maximum_objective_error"] <= 1e-9,
            "Recovery frontier does not match the full scheduling formulation")
    for contract in recovery["contracts"]:
        require(contract["grant_total"] + 4.05 <= contract["budget"] + 1e-8,
                "Recovery grant-plus-capacity spending exceeds its appropriation")
    with (RESULTS / "eu27_contract_frontiers.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    require(len(rows) == 84, "The principal frontier CSV is incomplete")
    for row in rows:
        spending = float(row["grant_expenditure"]) + float(row["prepaid_capacity_cost"])
        budget = float(row["budget"])
        require(math.isfinite(spending) and spending <= budget + 1e-8,
                "A frontier row violates the gross appropriation")
    print(json.dumps({"fixed_portfolio_cases": 84, "certified_portfolio_cases": 15,
                      "recovery_contracts": 3, "status": "passed"}, indent=2))


if __name__ == "__main__":
    main()
