# Retained Eurostat exposure data

`eu27_exposure_inputs.json` is copied without modification from:

`CMS_Replication/eu27_extension/inputs/eu27_exposure_inputs.json`

in the author's original replication archive. Its SHA-256 is:

`8d7deee92ab1303e77d41f914c9c0bf745f10f71d213ed14ad510b735d3ad060`

The source archive SHA-256 was:

`f4e6e2a5e8df1a0b82a7b80e56710d25237446acb91c89782dcc7400f24134fc`

Original public repository release: version 1.0.0, commit
`bc81e9e299d3527a59189cfe6c1b31d21b621044`.

https://github.com/kimphuctran/ai-investment-qualification/tree/bc81e9e299d3527a59189cfe6c1b31d21b621044

Eurostat dataset: `isoc_eb_ai`, Artificial intelligence by size class of enterprise.

https://doi.org/10.2908/ISOC_EB_AI

The source archive records a dataset update on 15 June 2026 and retrieval on 18 November 2026. These are the retained source's provenance dates; this research version does not claim a fresh Eurostat extraction.

The present experiments use `country_order`, `country_labels`, and `reference_weights`, corresponding to the retained 2024 small-enterprise adoption proportions (`size_code=10-49`). Other series in the frozen file are retained for integrity but are not used by the new contract study. Eurostat's `EL` code denotes Greece. The country-code sequence is used only to define reproducible synthetic factor assignments, not actual technological dependencies.

The normalized weights represent an explicitly chosen equal-cohort public-service exposure objective. They do not estimate investment productivity, monetary returns, qualification risk, or a national welfare ranking.
