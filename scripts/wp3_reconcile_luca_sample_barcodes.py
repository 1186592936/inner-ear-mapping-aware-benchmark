"""Reconcile Luca H5AD cell names with the six deposited raw-count barcodes."""

from __future__ import annotations

import gzip
import json
import pathlib
import re

import pandas as pd


ROOT = pathlib.Path(__file__).resolve().parents[2]
RAW = ROOT / "work/data/GSE244055/raw"
OUT = ROOT / "work/wp3/luca_external"


def main():
    obs = pd.read_csv(OUT / "obs.csv", index_col=0)
    lookup = {}
    raw_counts = {}
    for path in sorted(RAW.glob("*.gz")):
        with gzip.open(path, "rt") as handle:
            barcodes = [
                value.strip('"') for value in handle.readline().rstrip("\n").split("\t")[1:]
            ]
        sample = path.name.replace("_rawcounts.txt.gz", "")
        raw_counts[sample] = len(barcodes)
        for barcode in barcodes:
            lookup.setdefault(barcode, []).append(sample)
    rows = []
    for cell in obs.index.astype(str):
        base = re.sub(r"-\d+$", "", cell)
        hits = lookup.get(base, [])
        rows.append(
            {
                "cell": cell,
                "base_barcode": base,
                "raw_sample": hits[0] if len(hits) == 1 else "unresolved",
                "candidate_samples": "|".join(hits),
                "match_type": "unique" if len(hits) == 1 else ("multiple" if hits else "none"),
            }
        )
    result = pd.DataFrame(rows, index=obs.index)
    result["condition_group"] = obs["group"].astype(str)
    result["author_celltype"] = obs["author_celltype"].astype(str)
    result.to_csv(OUT / "sample_barcode_reconciliation.csv")
    summary = {
        "raw_sample_cell_counts": raw_counts,
        "match_type_counts": result["match_type"].value_counts().to_dict(),
        "sample_counts": result["raw_sample"].value_counts().to_dict(),
        "condition_by_sample": pd.crosstab(
            result["condition_group"], result["raw_sample"]
        ).to_dict(),
        "note": (
            "Unique barcode membership is retained. Unresolved or multi-sample "
            "cells are not assigned to a donor for held-out inference."
        ),
    }
    (OUT / "sample_barcode_reconciliation_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
