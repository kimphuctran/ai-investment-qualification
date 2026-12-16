# Engineering-stock headroom sensitivity

This structural sensitivity study checks whether
settlement-induced capital-instrument reversals depend on a single possible
engineering increment per beneficiary. It contains exact three-cohort models
with the same six-period horizon, one intervention per period, initial budget
2.4, contribution game, delivery law and financial settlement mechanisms as the
retained study.

The three configurations are:

| Identifier | Engineering ceiling | Initial engineering and qualification | Successful increments available per cohort |
|---|---:|---:|---:|
| `cap2_start1` | 2 | 1 | 1 |
| `cap3_start1` | 3 | 1 | 2 |
| `cap2_start0` | 2 | 0 | 2 |

Service is qualified stock divided by the chosen ceiling. Terminal engineering
credit uses the same denominator. This keeps both components on a unit scale.
Within a configuration, the denominator multiplies every policy value by the
same positive constant and cannot change the preferred policy. Absolute values
across different configurations are not treatment-effect comparisons because
initial stock and initial normalised service differ.

Each configuration crosses three delivery coefficients, five invalidation
probabilities and three terminal weights, yielding 45 comparisons. Direct-only
and mandatory-matching families are solved under locked and prompt settlement
on a 0.04 cash mesh. Every prompt-matching comparison is then refined at 0.01,
with continuous-finance lower and upper values obtained at budgets B and
B+(T-1)*0.01. Direct-only and locked financial values do not require a mesh
correction. Cash ceilings use rational arithmetic; stochastic expectations use
double-precision sums.

For contrasts whose 0.01 brackets contain zero, a separate numerical addendum
uses meshes 0.005 and then 0.0025, stopping at the first resolved sign. The
addendum is recorded before those solves. It changes numerical precision, not
the experimental parameter combinations. All remaining unresolved signs are
reported explicitly.

## Reproduction

From this directory, with Python 3 and NumPy, SciPy, pandas and Matplotlib:

```bash
python run_stock_extension.py --run
python check_stock_model.py
python refine_unresolved.py
python report_stock_extension.py
```

The supplied `protocol.json` was written before the retained grid was evaluated.
`--prepare` creates a protocol only when none exists; it does not overwrite the
retained design. `--run` verifies the frozen solver, runner and reference hashes.
To compare a fresh reproduction, preserve the original result directory first.

## Outputs

- `results/mechanism_grid.csv`: the coarse exact optimisation and independent
  forward-account evaluation for every condition and family.
- `results/instrument_regions.csv`: continuous-finance brackets and confirmed
  signs of matching-minus-direct comparisons before adaptive refinement.
- `results/final_instrument_regions.csv`: final comparisons, including the
  initially unresolved contrast refined to a 0.0025 mesh.
- `results/adaptive_cash_refinements.csv`: both additional precision levels
  applied to the sole initially unresolved contrast.
- `results/publication_summary.json`: final counts and all values reported in
  the manuscript fragment.
- `results/saturation_paths.csv`: exact period-specific expected stock,
  saturated fraction, service, expenditure and free reserve for selected laws.
- `results/baseline_checks.json`: equality of the generalised model with the
  original solver at ceiling2/start1, including 18 complete policies.
- `results/independent_checks.json`: encoding, terminal-expectation and
  one-period settlement checks across all three state spaces.
- `results/completion.json`: full design counts, arithmetic diagnostics and
  source hashes before adaptive refinement.
- `results/refinement_completion.json`: refinement counts and final number of
  unresolved comparison signs.
- `CMS_Stock_Headroom.pdf`: the enlarged-ceiling instrument-choice regions.
- `cms_stock_results.tex`: manuscript-ready results generated from the CSVs.

The original solver is retained unchanged in `reference/settlement_reference.py`
for the baseline comparison. This sensitivity module is separate from all frozen
EU27 sources and never changes the original programme-selection record. The
experiments are conditional model comparisons and do not estimate national
investment returns.

## Numerical interpretation

The continuous-finance brackets follow the analytic mesh argument, evaluated
with double-precision stochastic sums; they are not interval-arithmetic
certificates. At the final refined contrast, the computed endpoints agree to
13 decimal places and their raw intersection has a reversal of approximately
4.4e-15 from floating-point summation. The sign of this contrast is separated
from zero by 0.00104884, far above this arithmetic residual. Retained CSVs keep
the raw computed quantities instead of silently adjusting their endpoints.
