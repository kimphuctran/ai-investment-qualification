#!/usr/bin/env python3
"""Refresh explicitly selected public sources; retained extracts work offline.

Use --archive-metadata for the methodology pages, --refresh-data for SBS API
extracts. A refreshed API can be a different vintage from the paper. Neither
option changes missing observations into zeros or reconstructs confidentiality.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parent
DATA = {
    "sbs_sc_ovw_2024_small_counts.json": "https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/sbs_sc_ovw?lang=en&indic_sbs=ENT_NR&time=2024&size_emp=10-19&size_emp=20-49",
    "sbs_sc_ovw_size_availability_check.json": "https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/sbs_sc_ovw?lang=en&indic_sbs=ENT_NR&time=2024&geo=BE&nace_r2=S951",
}
METADATA = {
    "isoc_e_esms.html": "https://ec.europa.eu/eurostat/cache/metadata/en/isoc_e_esms.htm",
    "sbs_esms.html": "https://ec.europa.eu/eurostat/cache/metadata/en/sbs_esms.htm",
    "ai_news_20251211.html": "https://ec.europa.eu/eurostat/web/products-eurostat-news/w/ddn-20251211-2",
}


def retrieve(filename, url, folder, is_json=False):
    folder.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": "Research reproducibility archive"})
    with urllib.request.urlopen(request, timeout=45) as response:
        raw = response.read()
        # Retain useful provenance, excluding transport cookies.
        headers = {k: v for k, v in response.headers.items()
                   if k.lower() in {"date", "content-type", "last-modified", "etag"}}
    manifest = {"source_url": url, "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
                "sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw), "headers": headers}
    if is_json:
        data = json.loads(raw)
        if "error" in data:
            raise ValueError(data["error"])
        manifest["dataset_updated"] = data.get("updated")
    (folder / filename).write_bytes(raw)
    (folder / (filename + ".manifest.json")).write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {filename} ({len(raw):,} bytes)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh-data", action="store_true")
    parser.add_argument("--archive-metadata", action="store_true")
    args = parser.parse_args()
    if not (args.refresh_data or args.archive_metadata):
        parser.print_help()
        return
    if args.refresh_data:
        for filename, url in DATA.items():
            retrieve(filename, url, ROOT / "raw", True)
    if args.archive_metadata:
        for filename, url in METADATA.items():
            retrieve(filename, url, ROOT / "metadata")


if __name__ == "__main__":
    main()
