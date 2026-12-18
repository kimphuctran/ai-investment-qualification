# Public investment under revocable qualification: Replication code and data

Reproducibility materials for *Public investment under revocable qualification:
Co-financing, commitment release and review capacity*.

**Author:** Kim Phuc Tran  
Univ. Lille, ENSAIT, ULR2461, GEMTEX, F-59000 Lille, France  
International Chair in DS & XAI, International Research Institute for Artificial Intelligence and Digital Transformation, Dong A University, Da Nang, Vietnam  
**Corresponding author:** kim-phuc.tran@ensait.fr

This archive contains the numerical models, retained public observations,
experimental protocols and results supporting the manuscript and Online
Resource 1. Reproduction uses local data; internet access is unnecessary.

## Results dashboard

[Open the offline dashboard](docs/results-dashboard.html) after cloning or downloading the repository. The report runs in a local browser without a server.

![Running results dashboard](docs/images/interface.webp)

The view presents the retained programme comparisons and prospective paths from the EU27 extension. These are outputs of the specified models and scenarios, not country-level causal effects. The manuscript's original fixed revision remains the replication reference; the manifest on this branch accounts for current documentation.

## Repository and version

**Version:** 1.0.0  
**Release date:** 16 December 2026  
**Repository:** <https://github.com/kimphuctran/ai-investment-qualification>

Clone the repository with:

```bash
git clone https://github.com/kimphuctran/ai-investment-qualification.git
cd ai-investment-qualification
```

The manuscript cites a fixed Git commit. For replication of its reported
results, obtain that exact revision using the cited commit link or check out
that commit locally. The default branch may contain later changes. A ZIP
download of the cited revision provides the same tracked files without Git
metadata.

`CITATION.cff` contains the software citation metadata for version 1.0.0.
Please identify the exact Git commit when citing or reporting a reproduction.

On systems with `sha256sum`, verify the supplied files before running the
experiments:

```bash
sha256sum --check MANIFEST_SHA256.txt
```

The manifest excludes itself and Git/Python cache metadata. It describes the
retained distribution; do not regenerate it before checking that distribution.
Re-running an experiment can change outputs and recorded runtimes. After
intentional local changes, `python write_manifest.py` creates a manifest for
that modified copy rather than verifying the original release.

## Contents

| Directory or file | Purpose |
|---|---|
| `measurement/data/raw/` | Original Eurostat JSON-stat responses and retrieval manifests |
| `measurement/data/metadata/` | Retained statistical metadata and retrieval manifests |
| `measurement/data/prepare_eurostat.py` | Offline extraction of size, activity and technology-category panels |
| `measurement/analysis/analyse_eu27.py` | Country observations, reference weights, category-overlap bounds and denominator coverage |
| `measurement/reference/` | Retained country table and exposure inputs for exact reconstruction checks |
| `measurement/verify_measurement.py` | Source hashes and equality checks against the frozen experimental inputs |
| `exact_extension/` | Exact three-cohort model, mechanism comparisons, financial mesh brackets and dispatcher assessment |
| `eu27_extension/` | EU27 controller, fixed programme family, independent selection/validation and original diagnostic panels |
| `stock_extension/` | Engineering ceilings, zero-stock initialisation, 540 exact optimisation cells and refined instrument comparisons |
| `resource_controls/` | 98 additional EU27 sensitivity cells: scarce capacity, purchase prices, nested rollout paths and no-invalidation controls |
| `equilibrium_extension/` | General bounded-equilibrium solver and exact positive paid-capacity example |
| `runtime_environment.json` | Recorded Python, numerical-package and platform versions |
| `requirements.txt` | Exact package versions used for the retained computations |
| `MANIFEST_SHA256.txt` | File checksums for the distributed archive |
| `CITATION.cff` | Versioned software citation metadata |
| `DATA_SOURCES.md` | Retained Eurostat sources, retrieval records and reuse attribution |

All paths used by the executable files are resolved within this archive or
provided as command-line arguments. There are no private data sources or
dependencies on the author's working directory. The supplied observation vintage
was retrieved on 18 November 2026. Refreshing a source defines a different
extraction and is not part of reproducing the reported results.

## Software

The retained computations use Python 3.12, NumPy 2.3.5, SciPy 1.17.0,
pandas 2.2.3 and Matplotlib 3.10.8. Create a suitable Python environment
and install the versions from this directory:

```bash
python -m pip install -r requirements.txt
```

The exact solver integrates its stochastic branches without Monte Carlo.
The dispatcher and EU27 panels use fixed random seeds. Numerical differences
at machine precision may depend on the platform; elapsed times also depend
on hardware and concurrent load. Allow several minutes for the exact grid
and dispatcher assessment, and tens of minutes for the complete EU27 panel
on a contemporary CPU. These are planning estimates, not controlled timing
comparisons. Data reconstruction takes substantially less time.

Commands below are run from the repository root (or the top-level
`CMS_Replication` directory in the journal archive) unless stated otherwise. The model scripts replace their result files. Preserve a
copy of the distributed archive when comparing a rerun with retained results.

## 1. Reconstruct the observations and weights

```bash
python measurement/data/prepare_eurostat.py
python measurement/analysis/analyse_eu27.py --no-figures
python measurement/verify_measurement.py
```

The extraction verifies source hashes, retains observation flags, and
checks the common total-size observations across the two ICT datasets.
The analysis reconstructs all 27 country observations and the reference
weight vector. Verification compares every reconstructed input field with
the frozen `eu27_extension/inputs/eu27_exposure_inputs.json`, and compares
the country table with its retained reference. It does not overwrite the
frozen input file.

Eurostat percentages supply exposure weights for equally sized hypothetical
country cohorts. They do not estimate contribution preferences, delivery
probabilities, qualification loss, programme costs, national populations,
or monetary returns. Missing SBS count components remain missing. The
code does not reconstruct confidential counts or substitute population
weights for the stated exposure weights.

## 2. Reproduce the exact calculations

```bash
python exact_extension/run_experiments.py --original-reference exact_extension/validation_reference/original_exact_fund.py
python exact_extension/report_exact_extension.py
python exact_extension/validate_dispatcher.py --episodes 4096
python exact_extension/report_dispatcher.py
```

These commands reproduce the 405 optimisation cells, 243 cross-model
policy evaluations, 108 selected cash-mesh comparisons, 45 refined
instrument-choice comparisons and 14 dispatcher-validation cells.
`exact_extension/README.md` identifies the individual outputs and the
independent reference modules. The dispatcher is evaluated against exact
Bellman action values only after it selects its actions; oracle values
do not enter its decisions.

Cash settlement meshes use resource units, while maximum reservations
can also be expressed in ticks. One tick is 0.4 resource units. Actual
cash, numerical withholding, blocked commitments and free reserves remain
separate in the exact accounts. Positive terminal credit retains final
capital awards in the exact action enumeration.

## 3. Reproduce the EU27 experiments

The supplied `protocol.json` is the retained design record. Reproduction
uses it directly; `--prepare` is unnecessary and deliberately refuses to
replace an existing protocol.

```bash
python eu27_extension/check_model.py
python eu27_extension/run_panel.py --run --workers 4
python eu27_extension/run_panel.py --controls --workers 4
python eu27_extension/report_panel.py
python eu27_extension/report_supplement.py
```

The first main stage uses 256 worlds for each of 16 programmes in four
environments. It selects the minimum estimated maximum-regret programme
and saves that choice before the 4096-world validation stage. Validation
keeps the programme family, objective and selected member fixed.
The diagnostic panels use separate seed namespaces, with 512 worlds per
cell, to examine planning-model misspecification and terminal engineering
value. `--workers` controls process concurrency, not the random design.

`eu27_extension/results/` contains the per-world `.npz` arrays and their
condition summaries. Each file identifies its environment, programme,
terminal weight, planning-model information and controller type. Output
arrays include qualified service, terminal stock/credit, actual spending,
blocked and free funds, interventions and country service. Programme
identifiers `c6`, `c11` and `c16` express capacity purchase prices in
ticks, equivalent to 2.4, 4.4 and 6.4 resource units.

`report_panel.py` rebuilds the programme and country tables, paired
comparisons, finite-family regret intervals, diagnostic summaries and
figures. It reads the previously frozen choice rather than selecting a
new programme. Its strict financial audit uses absolute residuals for
the identity `paid + free_budget + blocked = 21.6` on every retained
world. Return bounds and multiple-comparison constants are specified in
the code and in Online Resource 1.

If the validation run is interrupted after selection, completed files
can be retained and missing validation cells resumed with:

```bash
python eu27_extension/resume_panel.py --workers 4
```

The reporting command requires all main and diagnostic cells. A
partially completed panel does not constitute the reported comparison.

## Independent transition verification

```bash
python verification/strict_transition_audit.py --model-dir eu27_extension
```

The retained verification covers 24 selected chunks and reproduces their output
arrays exactly. It checks actual and planning transition accounts with zero
relative tolerance; the report script separately audits every retained final
account.

## Interpretation and provenance

The three-cohort benchmark and EU27 application differ in horizon,
budget and intervention capacity. Small-instance oracle losses do not
certify EU27 optimality. Exact mesh brackets concern the defined
continuous financial account; finite-family regret intervals concern
the fixed programme family and four tested environments. Neither is
an empirical confidence statement about unestimated national mechanisms.

Qualified operating service and terminal engineering value are distinct
outcomes. All programmes preserve the same qualification requirement
and reserve maximum liabilities before using later settlement releases.
Parameters and public priorities are stated model inputs. Country
labels identify exposure observations and reporting cohorts, rather
than country-specific estimates of technological capability.

The preprocessing files retain their source logic and local relative
paths. `measurement/PREPROCESSING_PROVENANCE.json` records the copied
file hashes and the successful reconstruction check. Raw-source
manifests retain query URLs, dates and checksums. Copyright and reuse
conditions for the source observations and metadata remain those of
their respective providers; this archive makes no additional licence
grant. `DATA_SOURCES.md` identifies the retained third-party sources and their
attribution records. Questions about the research code should be directed to
the corresponding author.


## Additional structural and resource sensitivities

The three additional directories keep the original programme-selection family,
its protocol and its independent validation sample unchanged. Their protocols
and random streams are separate from `eu27_extension`. Each additional directory
contains its own README, source hashes and retained results.

### Engineering headroom

From `stock_extension`, run:

```bash
python run_stock_extension.py --run
python check_stock_model.py
python refine_unresolved.py
python report_stock_extension.py
```

This evaluates 540 coarse exact optimisation cells and 135 prompt-matching
financial brackets. The sole comparison unresolved at mesh 0.01 is refined
through 0.005 and 0.0025. The final publication counts are in
`results/publication_summary.json` and `results/final_instrument_regions.csv`:
13/45 reversals for ceiling2/start1, 16/45 for ceiling3/start1, and 10/45 for
ceiling2/start0. `results/completion.json` records the state before adaptive
precision refinement; `results/refinement_completion.json` records the final
resolution of every sign. The normalisation changes with the engineering
ceiling, so objective levels across configurations are not treatment effects.

### Resource scarcity and rollout stability

From `resource_controls`, follow its README to reproduce the 98-cell design.
It contains 72 capacity-price cells, 24 nested 8/32/64-path planning cells and
two no-invalidation controls, each using 1,024 evaluation worlds. Prices are
reported in resource units; internal price identifiers count ticks of 0.4.
Planning random numbers are shared across candidate portfolios and nested
across path counts. Independent evaluation disturbances are shared across
controllers within a diagnostic panel. The separate 60-contrast simultaneous
capacity certificate does not enlarge or redefine the original 16-programme
regret family.

The stored `unfunded_review_backlog` field means **unassigned eligible review
backlog**; some of those reviews remain affordable. Capacity blocking and
budget blocking are realised-portfolio diagnostics, not estimates of optimal
shadow values. Blocking fractions average repeated periods within a world;
the reporting code clusters their standard errors by world.

### General bounded-equilibrium solver

From `equilibrium_extension`, run:

```bash
python check_equilibrium.py
python terminal_capacity.py
```

The general solver handles active lower and upper effort bounds and validates
against independent active-face enumeration. The terminal review example uses
rational cost comparisons and establishes strictly positive optimal value for
a paid extra review slot. The original experiment solver is retained for exact
baseline agreement, and its faster restricted active-set routine is used only
within its checked domain.
