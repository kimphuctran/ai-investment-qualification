# Review-capacity and rollout diagnostics

## Public investment under revocable qualification: Co-financing, commitment release and review capacity

Kim Phuc Tran  
Univ. Lille, ENSAIT, ULR2461, GEMTEX, F-59000 Lille, France  
International Chair in DS & XAI, International Research Institute for Artificial Intelligence and Digital Transformation, Dong A University, Da Nang, Vietnam  
Corresponding author: kim-phuc.tran@ensait.fr

This directory contains sensitivity experiments supporting the manuscript.
They are separate from the original sixteen-programme selection
and validation panel. They do not update its selected member or its finite-family
regret certificate.

## Model and experiment design

The immutable `reference/` files reproduce the original contribution game,
physical delivery, qualification transitions, financial settlement and five
portfolio-construction rules. `diagnostic_model.py` calls that implementation and records
additional path diagnostics. The original source files are not changed.

Every condition has 27 equal-sized cohorts, nine decision periods, a gross
budget of 21.6 resource units, initial engineering and qualification stocks of one,
and terminal engineering weight zero. One accounting tick is 0.4 resource units.
Only the designated policy/capacity/planning conditions change.

The capacity panel has 72 cells: three actual environments, two shared-slot
limits (3 and 9), two capital instruments (direct and mandatory matching with
prompt release), and six capacity choices. The choices are no expansion and
three additional review-only slots at prices 0, 0.4, 0.8, 1.2 and 2.4. The capital
award limit remains the shared-slot limit. Planners use the nominal law and
eight planning paths. A free expansion is distinct from no expansion.

Two further controls set actual qualification invalidation to zero for the
unexpanded K9 direct and matching programmes. Their planners remain nominal.
They use the same actual and planning draws as the nominal capacity conditions.

The rollout panel has 24 cells: two actual environments (increased invalidation
and joint adverse), two unexpanded K9 capital programmes, nominal versus informed
planning, and 8/32/64 planning paths. The actual disturbances are common across
all comparisons in each environment. At each decision, the implementation draws
a 64-path planning bank and uses its first L paths. Every path count consumes the
same random array shapes, so all smaller planning banks are literal prefixes.
Each count has the same marginal rollout sampling law as the reference method.

All 98 cells use 1,024 evaluation worlds. Diagnostic seeds are independent of the
original selection, validation and diagnostic seeds. Parameters, sample sizes,
seed rules, source hashes and definitions were stored in `protocol.json` before
these final panels ran.

## Reproduction

Dependencies are Python 3.12, NumPy 2.3.5 and Matplotlib 3.10.8. Run commands
from this directory. The supplied protocol must be preserved; `--prepare` is
only for generating a fresh design record in an empty experiment directory.

```bash
python run_diagnostics.py --run --workers 4
python report_diagnostics.py
```

To resume only missing cells after an interrupted run:

```bash
python run_diagnostics.py --resume --workers 4
```

This command resumes missing cells. A
`--stage capacity` or `--stage rollout` option restricts the execution stage.
Complete reporting requires both stages and the two no-invalidation controls.

`check_diagnostics.py` verifies the instrumented code against the original
retained validation outputs. For the standard archive directory layout:

```bash
python check_diagnostics.py --original-panel ../eu27_extension --workers 4
```

It reproduces every outcome array for the first 64 retained worlds in each of
the original 64 programme/environment cells. At 64 planning paths, the nested
implementation also reproduces the reference rollout's generator layout and
outcomes exactly in an eight-world joint-adverse matching check.

## Output interpretation

The `results/capacity/` and `results/rollout/` directories retain per-world NPZ
arrays and JSON summaries. Their filenames identify the actual environment,
programme, planning path count and planning information. Monetary arrays use
resource units, while programme definitions retain tick identifiers.
Recorded wall times include concurrent worker execution and are retained for
reproduction bookkeeping; this panel is not a controlled timing benchmark.

The report script creates:

- `programme_means.csv`: outcome means, Monte Carlo standard errors and resource diagnostics.
- `capacity_differences.csv`: expansion-minus-baseline paired differences, approximate pointwise intervals and simultaneous empirical Bernstein bounds across the 60 expansion comparisons.
- `capacity_endpoint_contrasts.csv`: the free-expansion and price-2.4 contrasts used in the compact supplementary table.
- `binding_fractions.csv`: capacity-blocked, budget-blocked and filled-slot fractions for each no-expansion programme, with Monte Carlo errors clustered by independent world.
- `terminal_joint_adverse.csv`: period-nine state, portfolio and service diagnostics for the direct and promptly settled matching programmes with nine shared slots.
- `planning_information_contrasts.csv`: informed-minus-nominal results at each planning path count.
- `planning_path_contrasts.csv`: paired 32-minus-8, 64-minus-8 and 64-minus-32 results within each planning model.
- `period_diagnostics.csv`: financial, backlog, delivery, saturation and utilisation means and standard errors at every decision period.
- `no_reset_controls.csv`: qualification-persistence checks using uniform period service.
- `CMS_Revision_Diagnostics.tex`: generated supplementary tables and experimental definitions.
- `CMS_Resource_Main_Results.tex`: a manuscript-ready interpretation of the diagnostic findings and their scope.
- `CMS_Diagnostic_Figures.tex`: figure environments with captions identifying the pointwise uncertainty bars.
- PDF and PNG figures for the capacity and planning-information panels.

Capacity binding is measured locally. `review_capacity_blocked` means all total
slots have been used, an eligible cohort remains without an intervention, and
the reserve left after maximum reservations could pay for another review.
`review_budget_blocked` means an eligible unserved review remains but the reserve
left after maximum reservations cannot pay for it. A filled slot limit alone
does not establish positive marginal capacity value. Period summaries report
fractions of worlds satisfying each condition.

`pre_budget`, `pre_review_backlog` and `pre_saturation` refer to the state before
portfolio choice. Blocked-capacity and blocked-budget indicators refer to the
portfolio just chosen and its residual reserve, before own-portfolio refunds.
`post_saturation` is after physical delivery. `period_uniform_service` records
the actual mean of cohort service in that period, after review and before
qualification invalidation. The exposure-weighted return can change with the
regime even when every cohort's service is nondecreasing.

An expansion comparison concerns the fixed controller used in the experiments.
It is not the difference between unrestricted optimal programme values.
The retrospective diagnosis of a finite rollout menu is separate from the
value of information under unrestricted optimal decision making. Pointwise
normal-approximation intervals for rollout controls are descriptive; they are
not the simultaneous finite-sample regret certificate of the original study.
