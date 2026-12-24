# AI investment and commitment

**English** · [Français](README.fr.md) · [Nederlands](README.nl.md) · [Tiếng Việt](README.vi.md)

Interactive research companion and reproducibility code by **Kim Phuc Tran**.

The study examines how public grants, private co-financing, enforceable review
access and scarce institutional capacity jointly determine investment and
qualified service. The interface makes the model's financing trade-offs and
information requirements available for exploration.

![Investment frontier explorer](docs/assets/preview.jpg)

**Interactive explorer:** <https://kimphuctran.github.io/ai-investment-qualification/>

The web companion is served from `docs/`. It can also be opened locally as
`docs/index.html`; its data, charts and controls run in the browser without a
server or an external chart service.

## Interactive companion

- **Investment frontier:** compare saved calculations for three private-return
  patterns, four review capacities and seven funding positions.
- **The value of commitment:** vary participation surplus in an exact
  two-project example and see the resulting grant allocation and qualified service.
- **Recovery over time:** compare nine-period recovery paths for three
  contracts, each with its own total funding envelope.
- **EU27 exposure:** explore the retained Eurostat adoption observations and
  their normalized service weights, with France, Germany and Belgium highlighted.

The controls select the recorded numerical cases. The commitment illustration
evaluates its stated analytical formula. CSV downloads contain the retained
source tables, and the interface identifies the units and assumptions used.

## Repository contents

| Location | Contents |
| --- | --- |
| `demo_tools/` | Standard-library browser-data adapter and verification |
| `docs/` | Static browser interface, charts, controls and downloadable data |
| `qualification_contracts/` | Complete replication code, frozen inputs and numerical outputs |
| `qualification_contracts/contract_study/` | Financing frontiers, portfolio selection and recovery calculations |
| `qualification_contracts/source_data/` | Retained observations, normalized weights and source provenance |
| `qualification_contracts/incentives/` | Contract calculations and independent incentive checks |
| `qualification_contracts/qualification/` | Review-capacity, recovery and dependence checks |
| `CITATION.cff` | Software citation metadata |

## Reproduce the results

The retained software version is **2.0.0**. Its fixed code revision is
[`42f700041305bd524870d06131e3e1e480e416ff`](https://github.com/kimphuctran/ai-investment-qualification/tree/42f700041305bd524870d06131e3e1e480e416ff/qualification_contracts).

From the repository root:

```bash
cd qualification_contracts
python -m pip install -r requirements.txt
python contract_study/run_contract_study.py
python contract_study/portfolio_selection.py
python contract_study/recovery_paths.py
python verify_results.py
```

The [replication README](qualification_contracts/README.md) provides the complete
file map and independent verification commands. The frozen inputs permit offline
reproduction after dependency installation. Exact finite-state calculations use
linear programming and mixed-integer programming. Platform-dependent floating-point
residuals and execution times are recorded separately from scientific outcomes.

To check the retained files before rerunning the calculations:

```bash
cd qualification_contracts
sha256sum --check SHA256SUMS.txt
```

## Data and interpretation

The observed inputs are the retained **2024 Eurostat AI-adoption proportions for
enterprises employing 10–49 persons** in the 27 EU Member States. They define
normalized exposure weights for an equal-cohort public-service objective.
Investment costs, private returns, qualification-loss processes, review success
and capacity costs are specified model inputs.

Financial amounts are model units. Recovery periods are model periods. The
calculations describe the specified contracts and environments. Country names
identify the source of the exposure observations, rather than calibrated national
investment programmes.

[Data provenance](qualification_contracts/source_data/PROVENANCE.md) identifies
the retained observation archive and the [Eurostat dataset](https://doi.org/10.2908/ISOC_EB_AI).

## Citation and source terms

Use [`CITATION.cff`](CITATION.cff), identifying the exact Git commit used in a
reproduction. Source observations retain their provider's reuse conditions.
The bundled Lato fonts are distributed under the SIL Open Font License 1.1;
their license and conversion provenance are in `docs/assets/fonts/`.

**Author:** Kim Phuc Tran  
**ORCID:** [0000-0002-6005-1497](https://orcid.org/0000-0002-6005-1497)  
**Contact:** kim-phuc.tran@ensait.fr
