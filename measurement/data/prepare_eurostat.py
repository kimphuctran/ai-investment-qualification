#!/usr/bin/env python3
"""Build transparent CSV panels from the retained official Eurostat JSON-stat.

Run offline: python prepare_eurostat.py
Refresh the four official extracts first: python prepare_eurostat.py --refresh

No interpolation, confidential-cell reconstruction, enterprise-count weighting,
or causal/capability calibration is performed. Percentages retain API precision.
"""
import argparse
import csv
import datetime
from decimal import Decimal, ROUND_HALF_UP
import hashlib
import itertools
import json
import math
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "raw"
EU27 = ("AT", "BE", "BG", "HR", "CY", "CZ", "DK", "EE", "FI", "FR",
        "DE", "EL", "HU", "IE", "IT", "LV", "LT", "LU", "MT", "NL",
        "PL", "PT", "RO", "SK", "SI", "ES", "SE")
GEOS = ("EU27_2020",) + EU27
YEARS = ("2021", "2023", "2024", "2025")
SIZES = {"GE10": "All", "10-49": "Small", "50-249": "Medium", "GE250": "Large"}
QUERIES = {
    "isoc_eb_ai_any_pc_ent.json": ("isoc_eb_ai", "E_AI_TANY"),
    "isoc_eb_ain2_any_pc_ent.json": ("isoc_eb_ain2", "E_AI_TANY"),
    "isoc_eb_ai_generative_images_pc_ent.json": ("isoc_eb_ai", "E_AI_TPVSG"),
    "isoc_eb_ai_machine_learning_pc_ent.json": ("isoc_eb_ai", "E_AI_TML"),
}
COLUMNS = ["dataset_code", "indicator_code", "indicator_label", "geo", "jurisdiction",
           "year", "size_code", "size_class", "nace_code", "nace_label", "unit",
           "value_pct", "obs_status", "obs_status_label", "is_missing", "is_break",
           "low_reliability", "confidential", "missing_reason", "source_url",
           "raw_source_file", "dataset_updated", "retrieved_at_utc"]


def write_csv(name, rows, columns=COLUMNS):
    with (ROOT / name).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def refresh():
    RAW.mkdir(exist_ok=True)
    for filename, (dataset, indicator) in QUERIES.items():
        url = ("https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/"
               f"{dataset}?lang=en&indic_is={indicator}&unit=PC_ENT")
        with urllib.request.urlopen(url, timeout=45) as response:
            raw = response.read()
            headers = dict(response.headers.items())
        data = json.loads(raw)
        if "error" in data:
            raise ValueError(data["error"])
        (RAW / filename).write_bytes(raw)
        manifest = {"file": filename, "url": url,
                    "retrieved_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    "dataset_updated": data.get("updated"), "bytes": len(raw),
                    "sha256": hashlib.sha256(raw).hexdigest(), "headers": headers}
        (RAW / (filename + ".manifest.json")).write_text(
            json.dumps(manifest, indent=2), encoding="utf-8")


def panel(filename, sizes, naces, years=YEARS):
    data = json.loads((RAW / filename).read_text(encoding="utf-8"))
    manifest = json.loads((RAW / (filename + ".manifest.json")).read_text(encoding="utf-8"))
    if hashlib.sha256((RAW / filename).read_bytes()).hexdigest() != manifest["sha256"]:
        raise ValueError("Raw source checksum mismatch: " + filename)
    dataset, indicator = QUERIES[filename]
    dimension = data["dimension"]
    status_labels = data.get("extension", {}).get("status", {}).get("label", {})
    if naces is None:
        naces = list(dimension["nace_r2"]["category"]["index"])
    rows = []
    for geo, size, nace, year in itertools.product(GEOS, sizes, naces, years):
        coordinates = {"freq": "A", "size_emp": size, "nace_r2": nace,
                       "indic_is": indicator, "unit": "PC_ENT", "geo": geo, "time": year}
        index = 0
        for dim, length in zip(data["id"], data["size"]):
            index = index * length + dimension[dim]["category"]["index"][coordinates[dim]]
        key = str(index)
        value = data.get("value", {}).get(key)
        status = data.get("status", {}).get(key, "")
        if value is not None and (not math.isfinite(value) or not 0 <= value <= 100):
            raise ValueError(f"Invalid percentage at {coordinates}: {value}")
        rows.append({
            "dataset_code": dataset, "indicator_code": indicator,
            "indicator_label": dimension["indic_is"]["category"]["label"][indicator],
            "geo": geo, "jurisdiction": dimension["geo"]["category"]["label"][geo],
            "year": int(year), "size_code": size, "size_class": SIZES.get(size, size),
            "nace_code": nace, "nace_label": dimension["nace_r2"]["category"]["label"][nace],
            "unit": "PC_ENT", "value_pct": "" if value is None else value,
            "obs_status": status, "obs_status_label": status_labels.get(status, ""),
            "is_missing": int(value is None), "is_break": int("b" in status),
            "low_reliability": int("u" in status), "confidential": int("C" in status),
            "missing_reason": ("confidential" if "C" in status else "not_available_in_extract")
                              if value is None else "",
            "source_url": manifest["url"], "raw_source_file": "raw/" + filename,
            "dataset_updated": data["updated"], "retrieved_at_utc": manifest["retrieved_at_utc"],
        })
    return rows


def summarise(rows):
    return {"rows": len(rows), "observed": sum(not r["is_missing"] for r in rows),
            "missing": sum(r["is_missing"] for r in rows),
            "break_flagged": sum(r["is_break"] for r in rows),
            "low_reliability_flagged": sum(r["low_reliability"] for r in rows),
            "confidential_flagged": sum(r["confidential"] for r in rows)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    if args.refresh:
        refresh()
    size = panel("isoc_eb_ai_any_pc_ent.json", SIZES, ["C10-S951_X_K"])
    activity = panel("isoc_eb_ain2_any_pc_ent.json", ["GE10"], None)
    manufacturing = [r for r in activity if r["nace_code"] == "C"]
    generative = panel("isoc_eb_ai_generative_images_pc_ent.json", SIZES,
                       ["C10-S951_X_K"], ("2025",))
    machine_learning = panel("isoc_eb_ai_machine_learning_pc_ent.json", SIZES, ["C10-S951_X_K"])
    panels = {
        "ai_adoption_size_panel_eu27.csv": size,
        "ai_adoption_manufacturing_panel_eu27.csv": manufacturing,
        "ai_adoption_activity_panel_eu27.csv": activity,
        "ai_generative_content_size_2025.csv": generative,
        "ai_machine_learning_size_panel_eu27.csv": machine_learning,
    }
    for filename, rows in panels.items():
        write_csv(filename, rows)
    write_csv("ai_adoption_core_fr_de_be_eu.csv",
              [r for r in size if r["geo"] in ("FR", "DE", "BE", "EU27_2020")])
    # Retain structural gaps explicitly without inserting pseudo-observations.
    gaps = [
        {"dataset_code": "isoc_eb_ai / isoc_eb_ain2", "dimension": "year",
         "missing_selection": "2022", "reason": "AI module not collected/published in this year",
         "handling": "No synthetic row, zero, interpolation or imputation"},
        {"dataset_code": "isoc_eb_ain2", "dimension": "size_emp",
         "missing_selection": "10-49;50-249;GE250 within manufacturing C",
         "reason": "The public activity dataset contains only GE10",
         "handling": "Manufacturing retained separately; no industry-by-size cross-tab inferred"},
        {"dataset_code": "isoc_eb_ai", "dimension": "indicator/year",
         "missing_selection": "E_AI_TPVSG in 2021,2023,2024",
         "reason": "Picture/video/audio generation first collected separately in 2025",
         "handling": "Export 2025 observations only; earlier absence is not zero usage"},
    ]
    write_csv("structural_gaps.csv", gaps,
              ["dataset_code", "dimension", "missing_selection", "reason", "handling"])
    # The shared aggregate must agree between the size and activity extracts.
    size_lookup = {(r["geo"], r["year"]): r["value_pct"] for r in size if r["size_code"] == "GE10"}
    activity_lookup = {(r["geo"], r["year"]): r["value_pct"] for r in activity
                       if r["nace_code"] == "C10-S951_X_K"}
    if size_lookup != activity_lookup:
        raise ValueError("The shared GE10 aggregate differs between official datasets")
    # Compare the manuscript's rounded 2025 table without replacing that table.
    previous_path = ROOT.parent / "evidence" / "enterprise_ai_use_2025.csv"
    reconciliation = []
    if previous_path.is_file():
        with previous_path.open(encoding="utf-8-sig", newline="") as stream:
            for old in csv.DictReader(stream):
                country = old["jurisdiction"]
                geo = {"EU": "EU27_2020", "France": "FR", "Germany": "DE", "Belgium": "BE"}[country]
                new = next(r for r in size if r["geo"] == geo and r["year"] == 2025
                           and r["size_class"] == old["size_class"])
                old_value = float(old["enterprise_ai_use_pct"])
                exact = new["value_pct"]
                rounded = Decimal(str(exact)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)
                reconciliation.append({"jurisdiction": country, "size_class": old["size_class"],
                    "original_rounded_pct": old_value, "api_exact_pct": exact,
                    "api_rounded_1dp_pct": str(rounded),
                    "agrees_to_1dp": int(abs(float(rounded) - old_value) < 1e-9),
                    "same_scope": "NACE C-J,L-N,95.1; enterprises10+; PC_ENT; 2025"})
        write_csv("reconciliation_original_2025.csv", reconciliation,
                  ["jurisdiction", "size_class", "original_rounded_pct", "api_exact_pct",
                   "api_rounded_1dp_pct", "agrees_to_1dp", "same_scope"])
    summary = {name: summarise(rows) for name, rows in panels.items()}
    summary["shared_aggregate_crosscheck"] = "all 112 country-year cells agree exactly"
    summary["original_2025_reconciliation"] = {
        "rows": len(reconciliation),
        "agree_to_1dp": sum(r["agrees_to_1dp"] for r in reconciliation)}
    (ROOT / "extraction_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
