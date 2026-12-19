# Qualification-access investment contracts

Replication materials for *Public AI investment under revocable qualification: Commitment, co-financing and review capacity*.

Author: Kim Phuc Tran  
Affiliation: Univ. Lille, ENSAIT, ULR 2461, GEMTEX, F-59000 Lille, France  
Correspondence: kim-phuc.tran@ensait.fr  
Journal: Economics of Governance  
Software version: 2.0.0 (19 December 2026)

## Contents and interpretation

This package contains the exact priority-contract solver, portfolio selection,
multi-period recovery calculations, input observations, full result tables and
independent verification scripts. The model coordinates grants with access to a
scarce qualification resource. Private participation depends on the resulting
probability and duration of qualified operation.

The observed inputs are the frozen 2024 Eurostat AI-adoption proportions for
enterprises with 10-49 employed persons in all 27 EU Member States. The
normalized proportions are public-service exposure weights for equally sized
cohorts. Investment costs, private returns, qualification factors, dependency
assignments, review pass rates, budgets and capacity prices are specified
experimental inputs. All results are conditional on these inputs.

## Environment and execution

Python 3.12 and the package versions in `requirements.txt` were used. Install
those requirements in a Python environment:

```bash
python -m pip install -r requirements.txt
```

Run the following commands from this directory. They use the supplied local data
and do not need an internet connection after installation:

```bash
python contract_study/run_contract_study.py
python contract_study/portfolio_selection.py
python contract_study/recovery_paths.py
python verify_results.py
```

The commands reproduce 84 fixed-portfolio contracts, 15 portfolio/capacity
problems and three nine-period recovery contracts. All 64 qualification-factor
states are enumerated. The recovery paths use exact state summation. The first
and third commands also generate the publication figures in
`contract_study/results/`.

`verify_results.py` checks the reported case counts, numerical residuals and
optimality certificates. Portfolio problems have a per-instance time limit;
the recorded study solved every case to zero reported solver gap. On slower
hardware, a failed certificate check indicates an incomplete reproduction.

## Independent checks

```bash
python incentives/priority_contract_frontier.py
python incentives/check_frontier_boundary.py
python incentives/audit_incentive_frontier.py
python incentives/verify_commitment_example.py
python qualification/priority_alignment_audit.py
python qualification/frontier_audit.py
python qualification/horizon_frontier_audit.py
python qualification/qualification_checks.py
```

These checks cover the full scenario linear formulation, all priority
permutations in small instances, exact integer alignment comparisons, unit-time
recovery schedules, dependence identities, the strict commitment/discretion
example, and 21 analytical financing-boundary cases. Diagnostic JSON files are
written beside their scripts. Numerical acceptance uses a reported scale-aware
tolerance; a positive financing shortfall within that tolerance remains a
numerical diagnostic rather than an exact feasibility assertion.

## File map

| Location | Content |
|---|---|
| `incentives/priority_contract_frontier.py` | Score-crossing contract solver and unrestricted state-allocation LP |
| `incentives/check_frontier_boundary.py` | Analytical regression checks for endpoints and monetary scaling |
| `incentives/verify_commitment_example.py` | Exact fractional commitment calculations and an independent entry LP |
| `qualification/` | Independent priority, scheduling and dependence checks |
| `contract_study/run_contract_study.py` | EU27 fixed-portfolio frontiers and first figure |
| `contract_study/portfolio_selection.py` | Joint portfolio and capacity problems |
| `contract_study/recovery_paths.py` | Recovery contracts and second figure |
| `contract_study/results/` | Complete scenario inputs, contracts, summary tables and figures |
| `source_data/eu27_exposure_inputs.json` | Frozen Eurostat exposure observations and weights |
| `source_data/PROVENANCE.md` | Dataset and original release provenance |
| `software_environment.json` | Recorded runtime versions |
| `SHA256SUMS.txt` | Checksums of the distributed replication files |

The original exposure release is fixed at commit
`bc81e9e299d3527a59189cfe6c1b31d21b621044` in
<https://github.com/kimphuctran/ai-investment-qualification>.
The current contract code is in the `qualification_contracts` directory of the
same repository. The manuscript identifies the exact revision used for this
study. `CITATION.cff` contains the software citation metadata.

The one-round model assumes observed costs and returns, risk-neutral voluntary
participation, exogenous qualification events, one grant envelope and prepaid
review resources. A priority lottery is committed before investment and remains
unrevealed until contributions. The recovery extension considers one initial
qualification event, unit-duration successful reviews and no further loss of
qualification during the episode. Minimum grants induce weak participation;
the strict commitment example specifies positive private surpluses explicitly.
