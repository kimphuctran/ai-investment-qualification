# Public AI investment under revocable qualification

## Commitment, co-financing and review capacity

**Author:** Kim Phuc Tran  
**ORCID:** [0000-0002-6005-1497](https://orcid.org/0000-0002-6005-1497)  
**Software version:** 2.0.0, 19 December 2026

This repository contains the replication materials for a study of public
investment, private participation and the allocation of scarce qualification
reviews. The analysis characterizes how enforceable review entitlements affect
the public grant needed to finance investment and the resulting qualified
service. It also examines portfolio selection, partial enforcement, recovery
over time and the information needed to choose review capacity.

The current distribution uses exact finite-state calculations, linear
programming and mixed-integer programming. The qualification-contract study
is the maintained version of the repository.

## Replication materials

The complete executable distribution is in
[`qualification_contracts/`](qualification_contracts/). Its
[README](qualification_contracts/README.md) describes the model, file layout
and independent checks. It includes the retained observations, experimental
inputs, generated tables, figures and numerical verification results.

Run the principal calculations from that directory:

```bash
cd qualification_contracts
python -m pip install -r requirements.txt
python contract_study/run_contract_study.py
python contract_study/portfolio_selection.py
python contract_study/recovery_paths.py
python verify_results.py
```

The scripts resolve paths within the supplied distribution. The frozen inputs
permit offline reproduction after installing the dependencies. Additional
verification scripts are listed in the replication README.

## Data and interpretation

The observed inputs are the retained 2024 Eurostat AI-adoption proportions for
small enterprises in the 27 EU Member States. They define normalized public
service weights. Investment costs, private returns, qualification processes
and review costs are specified model inputs. The numerical results describe
the stated contracts and environments; they do not estimate causal effects
of national investment programmes.

[`source_data/PROVENANCE.md`](qualification_contracts/source_data/PROVENANCE.md)
documents the observation source and its frozen archive.
[`SHA256SUMS.txt`](qualification_contracts/SHA256SUMS.txt) verifies the
replication files. Re-running experiments can alter output timestamps and
execution times without changing the scientific results.

## Citation

Use the metadata in [`CITATION.cff`](CITATION.cff) and identify the exact Git
commit used. The article cites a fixed revision for the qualification-contract
software and a separate fixed revision for the retained observation source.

The default branch contains the current study. Superseded models and their
documentation have been removed from its current file tree. Historical
commits remain accessible for the source citations and research provenance.

Third-party data and the Springer LaTeX class retain their providers' terms.
Questions about the study and research code can be directed to
kim-phuc.tran@ensait.fr.
