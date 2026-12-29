"""Reconstruct original UMI counts for the exact 1,677 GSE207817 cells."""

from __future__ import annotations

import gzip
import json
import pathlib
import re

import numpy as np
import pandas as pd
import scipy.io
import scipy.sparse as sp


ROOT = pathlib.Path(__file__).resolve().parents[2]
WP3 = ROOT / "work/wp3"
RAW = ROOT / "work/data/GSE207817/raw"
OUT = ROOT / "work/wp3/gse207817_raw"
OUT.mkdir(parents=True, exist_ok=True)

SAMPLE_TO_GSM = {
    "Rod1": "GSM6319711_od1",
    "Rod2": "GSM6319712_od2",
    "vs1": "GSM6319713_vs1",
    "vs2": "GSM6319714_vs2",
    "Lod1": "GSM7795981_od3",
    "Lod2": "GSM7795982_od4",
    "vs3": "GSM7795983_vs3",
    "vs4": "GSM7795984_vs4",
}

SAMPLE_META = {
    "Rod1": {"individual": "Organ Donor #5", "age": "59", "sex": "female", "site": "organ donor right ear replicate 1"},
    "Rod2": {"individual": "Organ Donor #5", "age": "59", "sex": "female", "site": "organ donor right ear replicate 2"},
    "vs1": {"individual": "Patient #17", "age": "35", "sex": "male", "site": "vestibular schwannoma left ear"},
    "vs2": {"individual": "Patient #21", "age": "42", "sex": "male", "site": "vestibular schwannoma right ear"},
    "Lod1": {"individual": "Organ Donor #3", "age": "", "sex": "", "site": "organ donor left ear replicate 1"},
    "Lod2": {"individual": "Organ Donor #4", "age": "", "sex": "", "site": "organ donor left ear replicate 2"},
    "vs3": {"individual": "Patient #3", "age": "", "sex": "", "site": "vestibular schwannoma vs3"},
    "vs4": {"individual": "Patient #4", "age": "", "sex": "", "site": "vestibular schwannoma vs4"},
}


def main():
    subset = pd.read_csv(WP3 / "utricle_subset_obs.csv", index_col=0)
    subset.index = subset.index.astype(str)
    for key, value in SAMPLE_META.items():
        subset.loc[subset["Sample"].eq(key), list(value)] = list(value.values())

    # Union features and their symbols across the two released feature versions.
    feature_ids = {}
    sample_features = {}
    for sample, gsm in SAMPLE_TO_GSM.items():
        path = RAW / f"{gsm}_features.tsv.gz"
        with gzip.open(path, "rt") as handle:
            rows = [line.rstrip("\n").split("\t") for line in handle]
        sample_features[sample] = [row[0] for row in rows]
        for row in rows:
            feature_ids.setdefault(row[0], row[1])
    genes = sorted(feature_ids)
    gene_to_col = {gene: i for i, gene in enumerate(genes)}

    chunks, order = [], []
    raw_barcode_audit = []
    for sample in SAMPLE_TO_GSM:
        gsm = SAMPLE_TO_GSM[sample]
        cells = subset.index[subset["Sample"].eq(sample)].tolist()
        bars = pd.read_csv(RAW / f"{gsm}_barcodes.tsv.gz", header=None)[0].astype(str)
        bar_to_row = {}
        for i, barcode in enumerate(bars):
            bar_to_row.setdefault(re.sub(r"-\d+$", "", barcode), i)
        wanted_rows = []
        for cell in cells:
            base = cell.rsplit("_", 1)[1]
            if base not in bar_to_row:
                raise KeyError(f"Raw barcode absent: {sample} {cell}")
            wanted_rows.append(bar_to_row[base])
        with gzip.open(RAW / f"{gsm}_matrix.mtx.gz", "rb") as handle:
            matrix = scipy.io.mmread(handle).tocsr().transpose().tocsr()
        selected = matrix[np.asarray(wanted_rows)]
        coo = selected.tocoo()
        feature_ids_sample = sample_features[sample]
        mapped_cols = np.fromiter(
            (gene_to_col[feature_ids_sample[j]] for j in coo.col),
            dtype=np.int64,
            count=len(coo.col),
        )
        aligned = sp.csr_matrix(
            (coo.data.astype(np.int32), (coo.row, mapped_cols)),
            shape=(len(cells), len(genes)),
        )
        chunks.append(aligned)
        order.extend(cells)
        raw_barcode_audit.append(
            {"sample": sample, "gsm": gsm, "raw_cells": len(bars), "selected_cells": len(cells)}
        )
    matrix = sp.vstack(chunks, format="csr")
    obs = subset.loc[order].copy()
    obs.to_csv(OUT / "obs.csv")
    pd.DataFrame({"ensembl_id": genes, "gene_symbol": [feature_ids[x] for x in genes]}).to_csv(
        OUT / "var.csv", index=False
    )
    sp.save_npz(OUT / "counts_raw.npz", matrix)
    meta = {
        "shape": list(matrix.shape),
        "nnz": int(matrix.nnz),
        "integer": bool(np.allclose(matrix.data, np.rint(matrix.data))),
        "min": float(matrix.data.min()),
        "max": float(matrix.data.max()),
        "samples": raw_barcode_audit,
        "mapping": SAMPLE_TO_GSM,
        "sample_metadata": SAMPLE_META,
        "note": "Exact 1,677 gEAR analysis cells reconstructed from deposited raw 10x UMI matrices.",
    }
    (OUT / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
