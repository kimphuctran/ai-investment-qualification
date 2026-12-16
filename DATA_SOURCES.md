# Data sources and attribution

## Retained Eurostat observations

Source: Eurostat, European Commission. All source responses and metadata listed
below were retrieved on **18 November 2026**. Each retained manifest records its
exact query URL, UTC retrieval timestamp and SHA-256 digest. Dataset update
timestamps describe the retained source vintage; they are distinct from the
retrieval date and the software release date.

The software release preserves these responses for offline reproduction. It
does not refresh the source data. A later API response constitutes a different
vintage and can change observations or flags.

| Dataset | Retained indicators and purpose | Dataset update in retained response |
|---|---|---|
| `isoc_eb_ai` | `E_AI_TANY` (any AI), `E_AI_TML` (machine learning), and `E_AI_TPVSG` (generation of pictures, videos and sound/audio), expressed as `PC_ENT` | 15 June 2026 |
| `isoc_eb_ain2` | `E_AI_TANY`, `PC_ENT`; activity-specific contextual extracts and cross-dataset checks | 15 June 2026 |
| `sbs_sc_ovw` | `ENT_NR` for 2024; enterprise-count coverage and size-availability checks | 30 September 2026 |

Dataset identifiers retained in the source documentation are
<https://doi.org/10.2908/ISOC_EB_AI> and
<https://doi.org/10.2908/SBS_SC_OVW>. The exact requested series are identified
by the query URLs below.

## Source files and retrieval records

### `measurement/data/metadata/ai_news_20251211.html`

- Source: [https://ec.europa.eu/eurostat/web/products-eurostat-news/w/ddn-20251211-2](https://ec.europa.eu/eurostat/web/products-eurostat-news/w/ddn-20251211-2)
- Retrieval record: [`measurement/data/metadata/ai_news_20251211.html.manifest.json`](measurement/data/metadata/ai_news_20251211.html.manifest.json)
- Retrieved at UTC: `2026-11-18T21:46:45.394323+00:00`

### `measurement/data/metadata/isoc_e_esms.html`

- Source: [https://ec.europa.eu/eurostat/cache/metadata/en/isoc_e_esms.htm](https://ec.europa.eu/eurostat/cache/metadata/en/isoc_e_esms.htm)
- Retrieval record: [`measurement/data/metadata/isoc_e_esms.html.manifest.json`](measurement/data/metadata/isoc_e_esms.html.manifest.json)
- Retrieved at UTC: `2026-11-18T21:46:38.832841+00:00`

### `measurement/data/metadata/sbs_esms.html`

- Source: [https://ec.europa.eu/eurostat/cache/metadata/en/sbs_esms.htm](https://ec.europa.eu/eurostat/cache/metadata/en/sbs_esms.htm)
- Retrieval record: [`measurement/data/metadata/sbs_esms.html.manifest.json`](measurement/data/metadata/sbs_esms.html.manifest.json)
- Retrieved at UTC: `2026-11-18T21:46:42.935279+00:00`

### `measurement/data/raw/isoc_eb_ai_any_pc_ent.json`

- Source: [https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/isoc_eb_ai?lang=en&indic_is=E_AI_TANY&unit=PC_ENT](https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/isoc_eb_ai?lang=en&indic_is=E_AI_TANY&unit=PC_ENT)
- Retrieval record: [`measurement/data/raw/isoc_eb_ai_any_pc_ent.json.manifest.json`](measurement/data/raw/isoc_eb_ai_any_pc_ent.json.manifest.json)
- Retrieved at UTC: `2026-11-18T19:44:50.312231+00:00`
- Dataset updated timestamp: `2026-06-15T11:00:00+0200`

### `measurement/data/raw/isoc_eb_ai_generative_images_pc_ent.json`

- Source: [https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/isoc_eb_ai?lang=en&indic_is=E_AI_TPVSG&unit=PC_ENT](https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/isoc_eb_ai?lang=en&indic_is=E_AI_TPVSG&unit=PC_ENT)
- Retrieval record: [`measurement/data/raw/isoc_eb_ai_generative_images_pc_ent.json.manifest.json`](measurement/data/raw/isoc_eb_ai_generative_images_pc_ent.json.manifest.json)
- Retrieved at UTC: `2026-11-18T19:44:50.306557+00:00`
- Dataset updated timestamp: `2026-06-15T11:00:00+0200`

### `measurement/data/raw/isoc_eb_ai_machine_learning_pc_ent.json`

- Source: [https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/isoc_eb_ai?lang=en&indic_is=E_AI_TML&unit=PC_ENT](https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/isoc_eb_ai?lang=en&indic_is=E_AI_TML&unit=PC_ENT)
- Retrieval record: [`measurement/data/raw/isoc_eb_ai_machine_learning_pc_ent.json.manifest.json`](measurement/data/raw/isoc_eb_ai_machine_learning_pc_ent.json.manifest.json)
- Retrieved at UTC: `2026-11-18T19:46:24.183351+00:00`
- Dataset updated timestamp: `2026-06-15T11:00:00+0200`

### `measurement/data/raw/isoc_eb_ain2_any_pc_ent.json`

- Source: [https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/isoc_eb_ain2?lang=en&indic_is=E_AI_TANY&unit=PC_ENT](https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/isoc_eb_ain2?lang=en&indic_is=E_AI_TANY&unit=PC_ENT)
- Retrieval record: [`measurement/data/raw/isoc_eb_ain2_any_pc_ent.json.manifest.json`](measurement/data/raw/isoc_eb_ain2_any_pc_ent.json.manifest.json)
- Retrieved at UTC: `2026-11-18T19:44:50.306825+00:00`
- Dataset updated timestamp: `2026-06-15T11:00:00+0200`

### `measurement/data/raw/sbs_sc_ovw_2024_small_counts.json`

- Source: [https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/sbs_sc_ovw?lang=en&indic_sbs=ENT_NR&time=2024&size_emp=10-19&size_emp=20-49](https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/sbs_sc_ovw?lang=en&indic_sbs=ENT_NR&time=2024&size_emp=10-19&size_emp=20-49)
- Retrieval record: [`measurement/data/raw/sbs_sc_ovw_2024_small_counts.json.manifest.json`](measurement/data/raw/sbs_sc_ovw_2024_small_counts.json.manifest.json)
- Retrieved at UTC: `2026-11-18T21:39:20.990502+00:00`
- Dataset updated timestamp: `2026-09-30T11:00:00+0200`

### `measurement/data/raw/sbs_sc_ovw_size_availability_check.json`

- Source: [https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/sbs_sc_ovw?lang=en&indic_sbs=ENT_NR&time=2024&geo=BE&nace_r2=S951](https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/sbs_sc_ovw?lang=en&indic_sbs=ENT_NR&time=2024&geo=BE&nace_r2=S951)
- Retrieval record: [`measurement/data/raw/sbs_sc_ovw_size_availability_check.json.manifest.json`](measurement/data/raw/sbs_sc_ovw_size_availability_check.json.manifest.json)
- Retrieved at UTC: `2026-11-18T21:41:21.795626+00:00`
- Dataset updated timestamp: `2026-09-30T11:00:00+0200`

## Derived files and measurement scope

`measurement/data/prepare_eurostat.py` reconstructs the observation panels from
the retained responses. `measurement/analysis/analyse_eu27.py` reconstructs the
country table and exposure weights. `measurement/PREPROCESSING_PROVENANCE.json`
records the preprocessing source hashes, and `measurement/verify_measurement.py`
checks the reconstructed quantities against the retained experimental inputs.

The principal model uses the 2024 small-enterprise AI-adoption rates for 27
equally sized hypothetical country cohorts. The EU aggregate is a separate
benchmark. These observations determine exposure weights; they do not estimate
national delivery probabilities, contribution preferences, programme costs or
investment returns. Activity-specific extracts, other technology categories
and enterprise-count coverage checks retain their separate descriptive roles.

Source observation flags and missing values are preserved. Confidential or
missing enterprise counts are not reconstructed or replaced with zeros.
Further scope definitions are retained in
[`measurement/data/EU27_DATA_NOTES.txt`](measurement/data/EU27_DATA_NOTES.txt).
The numerical experiment arrays outside `measurement/` are model-generated
outputs, rather than additional Eurostat observations.

## Copyright and reuse

Copyright and reuse conditions for Eurostat observations and retained metadata
remain those of their respective providers. The source attribution and
retrieval records above accompany the distributed files. This repository does
not replace those terms or grant additional rights in third-party material.

This software release makes no additional licence grant for the research code
or derived outputs. Questions about the research code and reuse permissions
should be directed to Kim Phuc Tran at <kim-phuc.tran@ensait.fr>.
