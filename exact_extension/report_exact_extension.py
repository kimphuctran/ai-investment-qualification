"""Refine instrument-ranking regions and produce manuscript tables and figure."""
from __future__ import annotations

from dataclasses import replace
from itertools import product
from pathlib import Path
from time import perf_counter
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

import settlement_model as m
from run_experiments import HAZARDS, DELIVERY, TERMINAL_WEIGHTS


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


def refine_regions():
    begin = perf_counter()
    rows = []
    for delivery, hazard, eta in product(DELIVERY, HAZARDS, TERMINAL_WEIGHTS):
        kernel = m.build_kernel(replace(m.Config(), delivery=delivery, reset_probability=hazard))
        direct = m.solve(kernel, "locked", 0.01, "direct_only", eta).initial_value
        locked = m.solve(kernel, "locked", 0.01, "matching_only", eta).initial_value
        prompt = m.solve(kernel, "prompt", 0.01, "matching_only", eta).initial_value
        prompt_upper = m.solve(kernel, "prompt", 0.01, "matching_only", eta,
                               extra_budget_units=5).initial_value
        rows.append({"delivery": delivery, "reset_probability": hazard, "terminal_weight": eta,
                     "cash_quantum": 0.01, "direct_value": direct,
                     "locked_matching_value": locked, "prompt_matching_lower": prompt,
                     "prompt_matching_upper": prompt_upper,
                     "locked_matching_minus_direct": locked - direct,
                     "prompt_difference_lower": prompt - direct,
                     "prompt_difference_upper": prompt_upper - direct,
                     "reversal_supported_by_bracket": bool(locked < direct - 1e-10 and prompt > direct + 1e-10),
                     "prompt_sign_unresolved_by_bracket": bool(prompt - direct <= 1e-10 and prompt_upper - direct >= -1e-10)})
    frame = pd.DataFrame(rows)
    frame.to_csv(RESULTS / "programme_region_brackets.csv", index=False, float_format="%.15g")
    info = {"combinations": len(frame),
            "locked_to_prompt_reversals_supported_by_continuous_budget_brackets": int(frame.reversal_supported_by_bracket.sum()),
            "prompt_sign_unresolved_by_bracket": int(frame.prompt_sign_unresolved_by_bracket.sum()),
            "largest_prompt_bracket_width": float((frame.prompt_matching_upper-frame.prompt_matching_lower).max()),
            "elapsed_seconds": perf_counter()-begin,
            "interpretation": "Design counts, not probabilities. Brackets are analytic continuous-budget bounds evaluated using float64 Bellman sums.",
            "numerical_check_tolerance": 1e-10}
    (RESULTS / "programme_region_checks.json").write_text(json.dumps(info, indent=2)+"\n")
    print(json.dumps(info), flush=True)
    return frame


def figure(frame):
    matplotlib.rcParams.update({"font.size": 10, "axes.titlesize": 11,
                                "axes.labelsize": 10, "pdf.fonttype": 42,
                                "ps.fonttype": 42})
    fig, axes = plt.subplots(3, 2, figsize=(7.1, 7.6), sharex=True, sharey=True,
                             layout="constrained")
    limit = float(np.max(np.abs(frame[["locked_matching_minus_direct", "prompt_difference_lower"]].to_numpy())))
    norm = TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit)
    cmap = plt.get_cmap("RdBu")
    for row, eta in enumerate(TERMINAL_WEIGHTS):
        sub = frame[frame.terminal_weight == eta]
        for col, field in enumerate(("locked_matching_minus_direct", "prompt_difference_lower")):
            ax = axes[row, col]
            matrix = sub.pivot(index="reset_probability", columns="delivery", values=field).reindex(index=HAZARDS, columns=DELIVERY).to_numpy()
            im = ax.imshow(matrix, origin="lower", aspect="auto", cmap=cmap, norm=norm,
                           extent=(-0.5, 2.5, -0.5, 4.5))
            for yi in range(5):
                for xi in range(3):
                    v = matrix[yi, xi]
                    ax.text(xi, yi, f"{v:+.3f}", ha="center", va="center",
                            color="white" if abs(v) > 0.63 * limit else "black", fontsize=9)
            ax.set_xticks(range(3), [f"{v:g}" for v in DELIVERY])
            ax.set_yticks(range(5), [f"{v:g}" for v in HAZARDS])
            ax.set_xticks(np.arange(-0.5, 3, 1), minor=True)
            ax.set_yticks(np.arange(-0.5, 5, 1), minor=True)
            ax.grid(which="minor", color="white", linewidth=0.6)
            ax.tick_params(which="minor", bottom=False, left=False)
            ax.set_title(("Locked commitments" if col == 0 else "Prompt settlement") + rf", $\eta={eta:g}$")
            if col == 0:
                ax.set_ylabel("Invalidation probability")
            if row == 2:
                ax.set_xlabel("Delivery coefficient")
    bar = fig.colorbar(im, ax=axes, location="bottom", shrink=0.86, pad=0.02, aspect=40)
    bar.set_label("Optimal matching-only value minus optimal direct-only value")
    fig.savefig(ROOT / "settlement_policy_regions.pdf", bbox_inches="tight")
    fig.savefig(ROOT / "settlement_policy_regions.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def tables_and_text(frame):
    nominal = pd.read_csv(RESULTS / "nominal_settlement_terminal.csv")
    selected = nominal.query("terminal_weight == 0")
    labels = {"locked": "Locked", "one_period_lag": "One-period lag", "prompt": "Prompt"}
    families = {"unrestricted": "Unrestricted", "direct_only": "Direct only", "matching_only": "Matching only"}
    rows = []
    for family in m.FAMILIES:
        for rule in m.RULES:
            r = selected.query("family == @family and settlement == @rule").iloc[0]
            rows.append(f"{families[family]} & {labels[rule]} & {r.objective:.6f} & {r.actual_cash:.6f} & {r.matched_grants:.4f} \\\\")
    tab = "\n".join(rows)
    minimax = pd.read_csv(RESULTS / "finite_policy_minimax_regret.csv")
    misspec = pd.read_csv(RESULTS / "model_misspecification.csv")
    mrows = []
    for rule in m.RULES:
        a = minimax.query("terminal_weight == 0 and family == 'unrestricted' and settlement == @rule").iloc[0]
        b = misspec.query("terminal_weight == 0 and family == 'unrestricted' and settlement == @rule and planning_model == 'nominal' and actual_model == 'more_resets'").iloc[0]
        c = misspec.query("terminal_weight == 0 and family == 'unrestricted' and settlement == @rule and planning_model == 'nominal' and actual_model == 'joint_adverse'").iloc[0]
        policy = {"nominal": "Nominal", "more_resets": "Higher invalidation", "joint_adverse": "Joint adverse"}[a.selected_planning_model]
        mrows.append(f"{labels[rule]} & {b.regret:.6f} & {c.regret:.6f} & {policy} & {a.selected_worst_regret:.6f} \\\\")
    mismatch_table = "\n".join(mrows)
    reversals = int(frame.reversal_supported_by_bracket.sum())
    text = r"""\subsection{Settlement, terminal value and instrument choice}
\label{sec:exact_settlement}

The exact three-cohort experiment separates contractual effects from approximate
dispatch. The initial engineering and qualification stocks equal one, the horizon
contains six decision periods, one intervention is available per period and the
initial reserve is 2.4 resource units. Every matched grant reserves its maximum
liability before the contribution response is known. Unused liabilities are
either retained to the horizon, released after one additional period, or released
at the end of the allocation period. Prompt settlement therefore makes funds
available at the next decision; it cannot finance another intervention in the
same period.

Cash is conservatively discretised with increment $\Delta_b=0.04$. The stage-game
coefficients are interpreted as their stated decimal rationals, and exact rational
arithmetic determines each ceiling $\Delta_b\lceil A/\Delta_b\rceil$. Actual payments
remain separate from the rounded charge. Backward induction enumerates the
stochastic transitions on 375 reachable engineering, qualification and exposure
states, together with free reserve and any pending settlement. Independent forward
occupancy propagation reconstructs the values and financial accounts. The retained
nominal optimum, 4.041375355, is reproduced; the largest backward and forward value
discrepancy across the mechanism panel is $3.56\times10^{-15}$.

\begin{table}[t]
\centering
\caption{Exact nominal outcomes under alternative settlement rules, with zero
terminal value. Payments use the original resource units; the objective is
exposure-weighted qualified service.}
\label{tab:exact_settlement}
\begin{tabular}{llrrr}
\toprule
Instrument family & Settlement & Service & Actual payment & Matched grants\\
\midrule
TABLE_ROWS
\bottomrule
\end{tabular}
\end{table}

Prompt settlement raises unrestricted optimal service from 4.041375 to 4.102581,
an increase of approximately 1.51\%. Expected matched interventions rise from
1.0000 to 2.0746, while actual payments rise from 1.912742 to 2.060359. The gain
therefore reflects the ability to reuse previously unavailable reserve, accompanied
by additional expenditure. It is not a reduction in the actual cost of a given
portfolio. A full additional settlement period yields service 4.094147. Direct-only
programmes are invariant to settlement because they have no unused matching
liability to release.

The mechanism panel crosses three delivery coefficients $(0.45,0.8,1.2)$, five
invalidation probabilities $(0,0.08,0.15,0.22,0.35)$ and three terminal coefficients
$\eta\in\{0,0.5,2\}$. Terminal value is
$\eta\sum_i\bar w_i x_{iT}/2$, with the fixed reference weights $\bar w_i$; it values
retained engineering stock in the same objective units and does not represent an
estimated resale price. Each of the 45 parameter combinations is solved under
three settlement rules and three instrument families, giving 405 optimisation
cells. The unrestricted family includes both capital instruments, whereas the two
restricted families permit direct grants only or matched grants only, together
with reviews and waiting.

\begin{figure}[t]
\centering
\includegraphics[width=\linewidth]{settlement_policy_regions.pdf}
\caption{Instrument-choice regions in the exact three-cohort model. Positive
values favour matching-only programmes; negative values favour direct-only
programmes. The figure uses the refined cash increment $\Delta_b=0.01$ and one
common colour scale. Prompt-settlement cells show the lower endpoint of the
continuous-cash difference bracket. The full numerical brackets accompany the
replication data.}
\label{fig:settlement_regions}
\end{figure}

In REVERSAL_COUNT of the 45 parameter combinations, matching-only investment has
lower optimal value under locked commitments but higher value after prompt
settlement. These reversals also hold when the matching value is replaced by its
conservative continuous-cash lower bound at $\Delta_b=0.01$. The count describes
the experimental grid, not a probability that one instrument is preferable.
Figure~\ref{fig:settlement_regions} shows that the comparison depends jointly on
delivery, invalidation and terminal valuation. A recommendation for or against
matching without specifying settlement therefore leaves a consequential part of
the investment contract undefined.

Cash increments of 0.04, 0.02 and 0.01 are compared in 108 selected nominal and
joint-adverse cells. The analytic cash-mesh comparison bounds the continuous-cash
value between the discretised value at $B$ and the same model at
$B+\max(0,T-1-\ell)\Delta_b$, where $\ell$ is the additional settlement lag; locked
commitments require no budget correction. Within these selected cells, at
$\Delta_b=0.01$, the largest bracket width is 0.002882 objective units.
Across the separate 45-combination policy-region panel, the largest prompt
matching bracket width is 0.014454; every sign is resolved by its bracket.
For unrestricted nominal investment
with zero terminal value, prompt settlement gives the numerical bracket
$[4.102581,4.103210]$, while the one-period-lag bracket collapses numerically at
4.094147. The displayed endpoints are numerical evaluations of analytic bounds,
not interval-arithmetic certificates for floating-point evaluation.

Positive terminal value changes the final action problem, so final-period grants
remain in the action set. In the nominal unrestricted case with $\eta=2$, qualified
service is 4.041050 under locked commitments and 4.102272 under prompt settlement;
the corresponding expected terminal stocks are 0.880895 and 0.896807. Objective
values are compared within a fixed $\eta$, since changing $\eta$ changes the public
valuation of retained stock. The small service reductions relative to $\eta=0$
reflect this trade-off, rather than a deterioration of the optimum for an unchanged
objective.

\subsection{Separating model error from dispatch approximation}
\label{sec:exact_misspecification}

Three exact planning policies are obtained under nominal mechanics, increased
invalidation $(p=0.22)$, and a joint-adverse model
$(\lambda,c,\sigma,p)=(0.45,1.6,0.05,0.22)$. Every policy is then evaluated under
all three actual models, while observing the realised engineering state,
qualification, free reserve and settlement queue. The environment is fixed within
each evaluation; it does not switch adversarially at every state. All 243
policy and environment evaluations integrate their transition probabilities, so the
reported differences contain no Monte Carlo selection noise.

\begin{table}[t]
\centering
\caption{Exact regret of nominal planning and finite-policy minimax regret.
The instrument family is unrestricted and $\eta=0$. Each regret is relative to the
correct-model optimum for the same settlement rule.}
\label{tab:exact_model_error}
\begin{tabular}{lrrlr}
\toprule
Settlement & Higher invalidation & Joint adverse & Selected planner & Worst regret\\
\midrule
MISMATCH_ROWS
\bottomrule
\end{tabular}
\end{table}

Under locked commitments, a nominally optimised policy loses 0.026909 service units
when invalidation increases and 0.038838 under joint-adverse mechanics. These losses
arise even with exact optimisation of the planning model. A separate finite-policy
comparison minimises maximum regret among the three planning policies over the
three evaluation models. With locked commitments it selects the higher-invalidation
planner and lowers maximum regret to 0.036452. With a one-period settlement lag or
prompt settlement, the nominal planner is selected instead. Robustness is thus a
property of the policy, contract and uncertainty set jointly; selecting the most
adverse planning model is not generally the minimax-regret decision.
"""
    text = text.replace("TABLE_ROWS", tab).replace("MISMATCH_ROWS", mismatch_table).replace("REVERSAL_COUNT", str(reversals))
    (ROOT / "cms_exact_results.tex").write_text(text)


if __name__ == "__main__":
    frame = refine_regions()
    figure(frame)
    tables_and_text(frame)
