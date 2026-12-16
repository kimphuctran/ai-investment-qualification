"""Verify retained source hashes and reconstruct the frozen modelling weights.

Run after data/prepare_eurostat.py and analysis/analyse_eu27.py. This check never
rewrites the experimental input file and requires no network connection.
"""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    sources = []
    for folder in (HERE / "data/raw", HERE / "data/metadata"):
        for manifest_path in sorted(folder.glob("*.manifest.json")):
            source = folder / manifest_path.name.removesuffix(".manifest.json")
            manifest = json.loads(manifest_path.read_text())
            observed = digest(source)
            assert observed == manifest["sha256"], source.name
            sources.append({"file": str(source.relative_to(HERE)), "sha256": observed})
    rebuilt_path = HERE / "analysis/eu27_exposure_inputs.json"
    frozen_path = HERE.parent / "eu27_extension/inputs/eu27_exposure_inputs.json"
    rebuilt = json.loads(rebuilt_path.read_text())
    frozen = json.loads(frozen_path.read_text())
    retained = json.loads((HERE / "reference/eu27_exposure_inputs.json").read_text())
    assert rebuilt == frozen == retained, "Reconstructed inputs differ from retained inputs"
    error = float(np.max(np.abs(np.asarray(rebuilt["reference_weights"])
                               - np.asarray(frozen["reference_weights"]))))
    country = pd.read_csv(HERE / "analysis/eu27_country_table.csv")
    reference = pd.read_csv(HERE / "reference/eu27_country_table.csv")
    pd.testing.assert_frame_equal(country, reference, check_exact=True)
    coverage = json.loads((HERE / "analysis/enterprise_count_coverage.json").read_text())
    assert coverage["complete_country_count"] == 19
    assert coverage["suppressed_components"] == 16
    availability = json.loads((HERE / "data/raw/sbs_sc_ovw_size_availability_check.json").read_text())
    sizes = availability["dimension"]["size_emp"]["category"]["index"]
    assert "10-49" not in sizes
    report = {
        "status": "passed",
        "raw_and_metadata_files_verified": len(sources),
        "source_hashes": sources,
        "all_input_fields_exactly_equal": True,
        "max_reference_weight_absolute_difference": error,
        "country_table_exactly_equal": True,
        "country_table_rows": len(country),
        "complete_enterprise_count_countries": coverage["complete_country_count"],
        "suppressed_enterprise_count_components": coverage["suppressed_components"],
        "direct_10_49_count_available": False,
        "frozen_input_sha256": digest(frozen_path),
        "scope": "Reconstruction of the retained vintage; no refresh or parameter fitting",
    }
    output = HERE / "analysis/measurement_verification.json"
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: value for key, value in report.items() if key != "source_hashes"}, indent=2))


if __name__ == "__main__":
    main()
