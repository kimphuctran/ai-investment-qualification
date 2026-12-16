#!/usr/bin/env python3
"""Reproduce EU27 descriptive exposure analysis from retained Eurostat extracts.

No enterprise counts, capabilities or causal transitions are imputed. The EU
aggregate is a benchmark, never a 28th national unit. Outputs are descriptive.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


COUNTRIES = ["AT", "BE", "BG", "CY", "CZ", "DE", "DK", "EE", "EL", "ES",
             "FI", "FR", "HR", "HU", "IE", "IT", "LT", "LU", "LV", "MT",
             "NL", "PL", "PT", "RO", "SE", "SI", "SK"]
SIZE_CODES = ["10-49", "50-249", "GE250"]
SIZE_NAMES = {"10-49": "Small", "50-249": "Medium", "GE250": "Large", "GE10": "All"}
SBS_COMPONENTS = list("CDEFGHIJLMN") + ["S951"]


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def normalise(x):
    x = np.asarray(x, dtype=float)
    assert np.isfinite(x).all() and (x >= 0).all() and x.sum() > 0
    return x / x.sum()


def distribution(x):
    """Finite-population, equally weighted country summaries; no sampling CI."""
    x = np.asarray(x, dtype=float)
    n, mean = len(x), x.mean()
    p = normalise(x)
    gini = np.abs(x[:, None] - x[None, :]).sum() / (2 * n * n * mean)
    return {"countries": n, "unweighted_country_mean_pct": float(mean),
            "median_pct": float(np.median(x)), "min_pct": float(x.min()), "max_pct": float(x.max()),
            "q25_pct": float(np.quantile(x, .25, method="linear")),
            "q75_pct": float(np.quantile(x, .75, method="linear")),
            "population_sd_pp": float(np.std(x, ddof=0)),
            "coefficient_of_variation": float(np.std(x, ddof=0) / mean),
            "gini_country_rates": float(gini),
            "theil_t_country_rates": float(np.sum(p[p > 0] * np.log(n * p[p > 0]))),
            "hhi_equal_cohort_exposure_weights": float(np.sum(p ** 2)),
            "effective_countries": float(1 / np.sum(p ** 2)),
            "top_five_share_equal_cohort_exposure": float(np.sort(p)[-5:].sum())}


def json_stat_cell(dataset, coordinates):
    index = 0
    for dim, size in zip(dataset["id"], dataset["size"]):
        position = dataset["dimension"][dim]["category"]["index"][coordinates[dim]]
        index = index * size + position
    key = str(index)
    values = dataset.get("value", {})
    value = values.get(key) if isinstance(values, dict) else values[index]
    status = dataset.get("status", {})
    flag = status.get(key, "") if isinstance(status, dict) else (status[index] or "")
    return value, flag


def extract_counts(data_dir, output):
    raw_path = data_dir / "raw" / "sbs_sc_ovw_2024_small_counts.json"
    raw = json.loads(raw_path.read_text())
    manifest = json.loads(raw_path.with_suffix(".json.manifest.json").read_text())
    rows, totals = [], []
    for geo in COUNTRIES:
        components = []
        for nace in SBS_COMPONENTS:
            for size in ("10-19", "20-49"):
                value, flag = json_stat_cell(raw, {"freq": "A", "indic_sbs": "ENT_NR",
                    "nace_r2": nace, "size_emp": size, "geo": geo, "time": "2024"})
                row = {"geo": geo, "year": 2024, "nace_r2": nace, "size_emp": size,
                       "enterprise_count": value, "obs_status": flag, "is_missing": value is None,
                       "confidential": "C" in flag, "dataset_code": "sbs_sc_ovw", "indicator": "ENT_NR",
                       "size_definition": "persons employed", "dataset_updated": raw["updated"],
                       "source_url": manifest["source_url"], "retrieved_at_utc": manifest["retrieved_at_utc"]}
                rows.append(row)
                components.append(row)
        missing = [r for r in components if r["is_missing"]]
        totals.append({"geo": geo, "year": 2024, "size_emp": "10-49",
                       "matched_activity_scope": "C-J,L-N,S951",
                       "required_components": 24, "observed_components": 24 - len(missing),
                       "complete_matching_scope_count": sum(r["enterprise_count"] for r in components) if not missing else None,
                       "complete": not missing,
                       "missing_components": ";".join(r["nace_r2"] + ":" + r["size_emp"] + ":" + r["obs_status"] for r in missing),
                       "used_for_model_weights": False})
    pd.DataFrame(rows).to_csv(data_dir / "sbs_2024_small_matching_scope_components.csv", index=False)
    pd.DataFrame(totals).to_csv(data_dir / "sbs_2024_small_matching_scope_counts.csv", index=False)
    report = {"dataset": "sbs_sc_ovw", "indicator": "ENT_NR", "year": 2024,
              "size_classes_summed": ["10-19", "20-49"], "activity_components": SBS_COMPONENTS,
              "countries_complete": [r["geo"] for r in totals if r["complete"]],
              "countries_incomplete": [r["geo"] for r in totals if not r["complete"]],
              "complete_country_count": sum(r["complete"] for r in totals),
              "suppressed_components": sum(r["confidential"] and r["is_missing"] for r in rows),
              "enterprise_weighted_eu27_vector_constructed": False,
              "reason": "Eight national totals require confidential components; no imputation or reconstruction. SBS annual enterprise populations also are not the ICT survey's point-in-time denominators.",
              "source_url": manifest["source_url"], "dataset_updated": raw["updated"]}
    write_json(output / "enterprise_count_coverage.json", report)
    return report


def make_figures(table, bounds, output, stats):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
        "axes.titlesize": 12, "axes.labelsize": 10, "xtick.labelsize": 9, "ytick.labelsize": 9,
        "pdf.fonttype": 42, "ps.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    ordered = table.sort_values("small_any_2024_pct")
    y = np.arange(len(ordered))
    colours = {"small": "#176C9F", "medium": "#28856B", "large": "#B9712B"}
    markers = {"small": "o", "medium": "s", "large": "^"}
    fig, ax = plt.subplots(figsize=(7.6, 9.0))
    for key, label in (("small", "Small (10–49)"), ("medium", "Medium (50–249)"), ("large", "Large (250+)")):
        ax.scatter(ordered[f"{key}_any_2024_pct"], y, s=31, marker=markers[key], color=colours[key], label=label, zorder=3)
    for position, (_, row) in zip(y, ordered.iterrows()):
        ax.plot([row["small_any_2024_pct"], row["large_any_2024_pct"]], [position, position], color="#CED5D9", linewidth=.8, zorder=1)
    ax.set_yticks(y, ordered["jurisdiction"])
    ax.set(xlim=(0, 100), ylim=(-.8, 26.8), xlabel="Use of at least one AI technology (%)",
           title="Enterprise AI use across the EU27 in 2024")
    ax.grid(axis="x", alpha=.2)
    ax.legend(loc="lower right", frameon=True, fontsize=9)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(figures / f"eu27_adoption_by_size_2024.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)

    subset = bounds[bounds["size_code"] == "10-49"].set_index("geo").loc[ordered["geo"]]
    fig, ax = plt.subplots(figsize=(7.6, 9.0))
    for position, (_, row) in zip(y, subset.iterrows()):
        ax.plot([row["scope_lower_2025_pct"], row["scope_upper_2025_pct"]], [position, position],
                color="#8F9BA3", linewidth=2.6, solid_capstyle="butt")
        ax.plot([row["scope_lower_2025_pct"], row["scope_lower_2025_pct"]], [position-.10, position+.10], color="#8F9BA3", linewidth=1.4)
    ax.scatter(subset["headline_2024_pct"], y, color="#176C9F", s=28, zorder=3)
    ax.scatter(subset["headline_2025_pct"], y, color="#A74435", s=25, marker="D", zorder=3)
    labels = [name + (" †" if geo == "NL" else "") for geo, name in zip(ordered["geo"], ordered["jurisdiction"])]
    ax.set_yticks(y, labels)
    ax.set(xlim=(0, 50), ylim=(-.8, 26.8), xlabel="Small enterprises using AI (%)",
           title="Reported uptake and 2025 category-overlap bounds")
    ax.grid(axis="x", alpha=.2)
    legend = [Line2D([], [], marker="o", color="#176C9F", linewidth=0, label="Reported 2024"),
              Line2D([], [], marker="D", color="#A74435", linewidth=0, label="Reported 2025"),
              Line2D([], [], color="#8F9BA3", linewidth=2.6, label="2025 pre-existing-category union bounds")]
    ax.legend(handles=legend, loc="lower right", frameon=True, fontsize=8.4)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(figures / f"eu27_taxonomy_bounds_2025.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.7, 4.5))
    frac = np.arange(28) / 27
    for size, key in (("Small", "small"), ("Medium", "medium"), ("Large", "large")):
        rates = table[f"{key}_any_2024_pct"].to_numpy()
        lorenz = np.r_[0, np.cumsum(np.sort(normalise(rates)))]
        ax.plot(frac, lorenz, color=colours[key], linewidth=1.8,
                label=f"{size} (Gini {stats[size]['gini_country_rates']:.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="#666666", linewidth=1, label="Equal country shares")
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Cumulative share of countries, ordered by uptake",
           ylabel="Cumulative equal-cohort exposure share", title="Dispersion of country uptake rates in 2024")
    ax.grid(alpha=.18)
    ax.legend(loc="upper left", fontsize=9)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(figures / f"eu27_equal_cohort_concentration_2024.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def run(data_dir, output, figures=True):
    output.mkdir(parents=True, exist_ok=True)
    panel = pd.read_csv(data_dir / "ai_adoption_size_panel_eu27.csv", keep_default_na=False)
    gen = pd.read_csv(data_dir / "ai_generative_content_size_2025.csv", keep_default_na=False)
    ml = pd.read_csv(data_dir / "ai_machine_learning_size_panel_eu27.csv", keep_default_na=False)
    for data in (panel, gen, ml):
        data["value_pct"] = pd.to_numeric(data["value_pct"], errors="raise")
        assert not data.duplicated(["geo", "year", "size_code"]).any()
        assert data["value_pct"].between(0, 100).all()
    assert set(panel["geo"]) == set(COUNTRIES + ["EU27_2020"])
    assert len(panel) == 448 and panel["is_missing"].sum() == 0
    national = panel[panel["geo"].isin(COUNTRIES)].copy()
    assert len(national) == 432
    national.to_csv(data_dir / "ai_adoption_national_panel_27.csv", index=False)
    panel[panel["geo"] == "EU27_2020"].to_csv(data_dir / "ai_adoption_eu_aggregate_benchmark.csv", index=False)

    def ordered(data, year, size):
        result = data[(data["year"] == year) & (data["size_code"] == size) & data["geo"].isin(COUNTRIES)].set_index("geo").loc[COUNTRIES]
        assert len(result) == 27
        return result

    table = pd.DataFrame({"geo": COUNTRIES, "jurisdiction": ordered(panel, 2024, "10-49")["jurisdiction"].tolist()})
    bounds = []
    stats = {}
    for size in SIZE_CODES + ["GE10"]:
        key = SIZE_NAMES[size].lower()
        d24, d25, g25 = ordered(panel, 2024, size), ordered(panel, 2025, size), ordered(gen, 2025, size)
        a24, a25, g = d24["value_pct"].to_numpy(), d25["value_pct"].to_numpy(), g25["value_pct"].to_numpy()
        assert (g <= a25 + 1e-12).all()
        lower, upper = np.maximum(0, a25 - g), a25.copy()
        table[f"{key}_any_2024_pct"] = a24
        table[f"{key}_2024_flag"] = d24["obs_status"].tolist()
        table[f"{key}_any_2025_pct"] = a25
        table[f"{key}_2025_flag"] = d25["obs_status"].tolist()
        table[f"{key}_new_category_2025_pct"] = g
        table[f"{key}_new_category_2025_flag"] = g25["obs_status"].tolist()
        table[f"{key}_scope_lower_2025_pct"] = lower
        table[f"{key}_scope_upper_2025_pct"] = upper
        stats[SIZE_NAMES[size]] = distribution(a24)
        stats[SIZE_NAMES[size]]["eu_published_rate_pct"] = float(panel[(panel["geo"] == "EU27_2020") & (panel["year"] == 2024) & (panel["size_code"] == size)]["value_pct"].iloc[0])
        stats[SIZE_NAMES[size]]["minimum_country"] = str(d24["jurisdiction"].iloc[np.argmin(a24)])
        stats[SIZE_NAMES[size]]["maximum_country"] = str(d24["jurisdiction"].iloc[np.argmax(a24)])
        for i, geo in enumerate(COUNTRIES):
            bounds.append({"geo": geo, "jurisdiction": table.loc[i, "jurisdiction"], "size_code": size,
                           "headline_2024_pct": a24[i], "headline_2025_pct": a25[i], "new_category_2025_pct": g[i],
                           "scope_lower_2025_pct": lower[i], "scope_upper_2025_pct": upper[i],
                           "flag_2024": d24.iloc[i]["obs_status"], "flag_2025": d25.iloc[i]["obs_status"],
                           "flag_new_category_2025": g25.iloc[i]["obs_status"],
                           "lower_minus_2024_pp": lower[i] - a24[i], "upper_minus_2024_pp": upper[i] - a24[i]})
    table["large_small_gap_2024_pp"] = table["large_any_2024_pct"] - table["small_any_2024_pct"]
    table["medium_small_gap_2024_pp"] = table["medium_any_2024_pct"] - table["small_any_2024_pct"]
    small = table["small_any_2024_pct"].to_numpy()
    median, q25, q75 = np.quantile(small, [.5, .25, .75], method="linear")
    table["small_2024_median_group"] = np.where(small <= median, "At_or_below_median", "Above_median")
    table["small_2024_quartile_group"] = np.where(small <= q25, "Bottom_quartile", np.where(small >= q75, "Top_quartile", "Middle_half"))
    table["equal_cohort_reference_weight"] = normalise(small)
    ml24 = ordered(ml, 2024, "10-49")
    table["small_machine_learning_2024_pct"] = ml24["value_pct"].to_numpy()
    table["small_machine_learning_2024_flag"] = ml24["obs_status"].tolist()
    table.to_csv(output / "eu27_country_table.csv", index=False)
    bound_table = pd.DataFrame(bounds)
    bound_table.to_csv(output / "eu27_taxonomy_bounds_2025.csv", index=False)

    lo = table["small_scope_lower_2025_pct"].to_numpy()
    hi = table["small_scope_upper_2025_pct"].to_numpy()
    weight_lo = lo / (lo + hi.sum() - hi)
    weight_hi = hi / (hi + lo.sum() - lo)
    inputs = {"schema_version": "eu27_exposure_v1", "country_order": COUNTRIES,
              "country_labels": table["jurisdiction"].tolist(), "country_code_note": "Eurostat EL denotes Greece; it is not an omitted GR record.",
              "reference_year": 2024, "size_code": "10-49", "reference_exposure_pct": small.tolist(),
              "reference_weights": normalise(small).tolist(),
              "reported_2025_exposure_pct": hi.tolist(), "reported_2025_weights": normalise(hi).tolist(),
              "scope_lower_2025_pct": lo.tolist(), "scope_upper_2025_pct": hi.tolist(),
              "new_category_2025_pct": table["small_new_category_2025_pct"].tolist(),
              "scope_weight_marginal_lower_2025": weight_lo.tolist(), "scope_weight_marginal_upper_2025": weight_hi.tolist(),
              "machine_learning_2024_small_pct": ml24["value_pct"].tolist(),
              "machine_learning_2024_small_weights": normalise(ml24["value_pct"]).tolist(),
              "data_flags": {"reference_2024": table["small_2024_flag"].tolist(),
                             "reported_2025": table["small_2025_flag"].tolist(),
                             "new_category_2025": table["small_new_category_2025_flag"].tolist()},
              "country_groups": {"median_2024_small_pct": float(median), "q25_2024_small_pct": float(q25), "q75_2024_small_pct": float(q75),
                    "quantile_method": "linear interpolation; groups fixed from 2024 observed small-enterprise rates before policy evaluation",
                    "at_or_below_median": table.loc[small <= median, "geo"].tolist(),
                    "above_median": table.loc[small > median, "geo"].tolist(),
                    "bottom_quartile": table.loc[small <= q25, "geo"].tolist(),
                    "top_quartile": table.loc[small >= q75, "geo"].tolist()},
              "scope": "Enterprises with 10–49 employees and self-employed persons; NACE Rev.2 sections C–J,L–N and group95.1; EU aggregate excluded from national objects",
              "source_urls": sorted(set(panel["source_url"]) | set(gen["source_url"]) | set(ml["source_url"])),
              "dataset_codes": ["isoc_eb_ai"], "dataset_updated": sorted(set(panel["dataset_updated"])),
              "extraction_timestamps": sorted(set(panel["retrieved_at_utc"]) | set(gen["retrieved_at_utc"]) | set(ml["retrieved_at_utc"])),
              "weighting": "Normalised adoption rates for 27 equal-size hypothetical enterprise cohorts; not enterprise-population weights, national needs, capabilities or euro allocations",
              "taxonomy_bound_interpretation": "Bounds describe unknown overlap with the newly included 2025 image/video/audio category. They are not confidence intervals or fully harmonised temporal changes. Marginal normalised-weight extrema are not jointly attainable in general.",
              "population_weights_available": False}
    write_json(output / "eu27_exposure_inputs.json", inputs)
    group_summary = table.groupby("small_2024_quartile_group").agg(countries=("geo", "size"), small_mean_pct=("small_any_2024_pct", "mean"),
        medium_mean_pct=("medium_any_2024_pct", "mean"), large_mean_pct=("large_any_2024_pct", "mean"),
        large_small_gap_mean_pp=("large_small_gap_2024_pp", "mean")).reset_index()
    group_summary.to_csv(output / "eu27_adoption_group_summary.csv", index=False)
    count_report = extract_counts(data_dir, output)
    summary = {"national_units": 27, "eu_aggregate_included_as_country": False, "national_panel_cells": len(national),
               "reference_2024_size_summaries": stats,
               "median_large_small_gap_2024_pp": float(table["large_small_gap_2024_pp"].median()),
               "min_large_small_gap_2024_pp": float(table["large_small_gap_2024_pp"].min()),
               "max_large_small_gap_2024_pp": float(table["large_small_gap_2024_pp"].max()),
               "countries_large_exceeds_medium_exceeds_small": int(((table["large_any_2024_pct"] > table["medium_any_2024_pct"]) & (table["medium_any_2024_pct"] > table["small_any_2024_pct"])).sum()),
               "small_2025_lower_above_2024": table.loc[lo > small, "geo"].tolist(),
               "small_2025_lower_above_2024_excluding_NL_break": table.loc[(lo > small) & (table["geo"] != "NL"), "geo"].tolist(),
               "small_2025_reported_above_2024": table.loc[hi > small, "geo"].tolist(),
               "national_panel_break_cells": int(national["is_break"].sum()),
               "reference_2024_flagged_cells": int((national[(national["year"] == 2024)]["obs_status"] != "").sum()),
               "small_2024_any_vs_machine_learning_spearman": float(table["small_any_2024_pct"].corr(table["small_machine_learning_2024_pct"], method="spearman")),
               "enterprise_count_coverage": count_report,
               "interpretation": "Descriptive country dispersion, not standard errors, population allocation shares, measured capabilities or causal investment effects."}
    write_json(output / "eu27_descriptive_summary.json", summary)
    if figures:
        make_figures(table, bound_table, output, stats)
    print(json.dumps({"countries": len(table), "input_file": str(output / "eu27_exposure_inputs.json"),
                      "median_small_2024_pct": float(median), "complete_count_countries": count_report["complete_country_count"]}, indent=2))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    root = Path(__file__).resolve().parent.parent
    parser.add_argument("--data", type=Path, default=root / "data")
    parser.add_argument("--output", type=Path, default=root / "analysis")
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args()
    run(args.data.resolve(), args.output.resolve(), figures=not args.no_figures)
