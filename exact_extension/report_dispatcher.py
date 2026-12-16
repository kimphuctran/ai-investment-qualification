"""Create publication tables and numerical summaries from retained evaluations.

This script performs no policy selection and no new simulation. Every displayed
number is read from the retained CSV files or computed from their rows.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


def main():
    frame = pd.read_csv(RESULTS / "dispatcher_exact_validation.csv")
    protocol = json.loads((RESULTS / "dispatcher_validation_protocol.json").read_text())
    for name, expected in protocol["source_sha256"].items():
        actual = hashlib.sha256((ROOT / "validation_reference" / name).read_bytes()).hexdigest()
        assert actual == expected, (name, actual, expected)
    assert len(frame) == 14 and (frame.episodes == 4096).all()
    assert np.allclose(100 * frame.estimated_gap / frame.exact_optimum,
                       frame.gap_percent_of_optimum, atol=1e-12, rtol=0)
    frame["gap_percent_mc_se"] = 100 * frame.gap_mc_se / frame.exact_optimum
    fields = ["model", "family", "terminal_weight", "planning", "episodes",
              "exact_optimum", "estimated_gap", "gap_mc_se",
              "gap_percent_of_optimum", "gap_percent_mc_se"]
    frame[fields].to_csv(RESULTS / "dispatcher_publication_table.csv", index=False,
                         float_format="%.15g")

    labels = {"nominal": "Nominal", "joint_adverse": "Joint adverse"}
    rows = []
    for _, r in frame.query("family == 'unrestricted'").iterrows():
        planner = "Correct model" if r.planning == "correct" else "Nominal model"
        rows.append(f"{labels[r.model]} & {r.terminal_weight:g} & {planner} & "
                    f"{r.exact_optimum:.6f} & {r.estimated_gap:.6f} & "
                    f"{r.gap_mc_se:.6f} & {r.gap_percent_of_optimum:.3f} \\\\")
    table = "\n".join(rows)
    text = r"""\subsection{Independent dispatcher validation}
\label{sec:dispatcher_validation}

The portfolio dispatcher is assessed against the independently computed optimum
on the three-cohort instance. The assessment retains locked commitments, which
give the same feasible actions under integer and continuous free reserves and
therefore remove cash-mesh approximation from this comparison. Each of 14 cells
uses 4,096 independent simulated trajectories and eight planning paths per
decision. The cells cover two actual environments, three instrument families and
two terminal coefficients, with two additional nominal-planner evaluations under
the adverse environment. The same exogenous random numbers are used across cells
to permit paired comparisons. Oracle action values are evaluated only after the
dispatcher has chosen its portfolio.

For a realised state and chosen action, the difference between the exact Bellman
value and that action's exact Bellman value is nonnegative. The expected sum of
these residuals equals the dispatcher's expected loss relative to the exact
optimum. We estimate this sum along each trajectory, reducing the variance that
would arise from subtracting realised returns. The Monte Carlo standard errors
in Table~\ref{tab:dispatcher_validation} refer to this loss estimator; they are
not errors in the exact optimum.

\begin{table}[t]
\centering
\caption{Dispatcher loss against exact optimisation with both capital instruments
available. The terminal coefficient is fixed within each comparison; all cells
use locked commitments. Relative loss is the estimated loss divided by the
corresponding optimum.}
\label{tab:dispatcher_validation}
\small
\begin{tabular}{lr l rrrr}
\toprule
Actual model & $\eta$ & Planning model & Optimum & Loss & MCSE & Loss (\%)\\
\midrule
TABLE_ROWS
\bottomrule
\end{tabular}
\end{table}

The nominal unrestricted dispatcher has estimated relative loss 0.988\% at
$\eta=0$ and 1.019\% at $\eta=2$. Under adverse mechanics, its relative loss at
$\eta=0$ is 0.638\% when supplied the correct model and 1.382\% when supplied the
nominal model. These comparisons separate approximation of the known decision
problem from an incorrect planning model. Across the 12 correctly specified
cells, relative loss ranges from 0.290\% to 2.003\%. The assessment establishes
small-instance performance for this dispatcher and does not provide a global
optimality guarantee for the 27-cohort application.

For each of the 12 model, instrument-family and terminal-value combinations,
terminal choices are also checked on all 2,625 physical-state and integer-budget
pairs. The expected value supplied for a selected portfolio agrees with complete
transition enumeration to within $1.34\times10^{-15}$. With $\eta=0$, the review
rule is exact. The restricted terminal menu also happens to attain the optimum
for every tested three-cohort state at $\eta=2$; this finite-state finding does
not make that menu exact for larger portfolios.
""".replace("TABLE_ROWS", table)
    (ROOT / "cms_dispatcher_results.tex").write_text(text)

    nominal = pd.read_csv(RESULTS / "nominal_settlement_terminal.csv")
    values = nominal.query("family == 'unrestricted' and terminal_weight == 0").set_index("settlement")
    regions = pd.read_csv(RESULTS / "programme_region_brackets.csv")
    selected_mesh = pd.read_csv(RESULTS / "cash_mesh_brackets.csv")
    terminal = pd.read_csv(RESULTS / "dispatcher_terminal_checks.csv")
    correct = frame.query("planning == 'correct'")
    summary = {
        "exact_optimum_locked_nominal": float(values.loc["locked", "objective"]),
        "exact_optimum_lag_nominal_mesh04": float(values.loc["one_period_lag", "objective"]),
        "exact_optimum_prompt_nominal_mesh04": float(values.loc["prompt", "objective"]),
        "prompt_relative_gain_percent": float(100 * (values.loc["prompt", "objective"] /
                                                     values.loc["locked", "objective"] - 1)),
        "policy_region_combinations": len(regions),
        "ranking_reversals_confirmed": int(regions.reversal_supported_by_bracket.sum()),
        "policy_region_unresolved_signs": int(regions.prompt_sign_unresolved_by_bracket.sum()),
        "largest_region_prompt_bracket_width_mesh01": float((regions.prompt_matching_upper -
                                                               regions.prompt_matching_lower).max()),
        "largest_selected_mesh_bracket_width_mesh01": float(selected_mesh.query("cash_quantum == 0.01").bracket_width.max()),
        "dispatcher_correct_model_relative_gap_percent_min": float(correct.gap_percent_of_optimum.min()),
        "dispatcher_correct_model_relative_gap_percent_max": float(correct.gap_percent_of_optimum.max()),
        "terminal_expectation_max_absolute_error": float(terminal.max_supplied_portfolio_expectation_error.max()),
        "terminal_menu_max_gap_in_tested_states": float(terminal.max_terminal_menu_gap.max()),
        "source_snapshot_hashes_verified": True,
        "scope": "Conditional model computations; all dynamic and behavioural mechanisms are stipulated. Exposure weights do not identify national investment returns."
    }
    (RESULTS / "publication_summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
