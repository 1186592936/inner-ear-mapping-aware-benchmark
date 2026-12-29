"""Reconstruct original GSE244055 raw counts for uniquely matched cells."""

from __future__ import annotations

import gzip
import json
import pathlib
import re

import numpy as np
import pandas as pd
import scipy.sparse as sp


ROOT = pathlib.Path(__file__).resolve().parents[2]
WP3 = ROOT / "work/wp3"
RAW = ROOT / "work/data/GSE244055/raw"
OUT = WP3 / "luca_external_raw"
OUT.mkdir(parents=True, exist_ok=True)


def main():
    obs = pd.read_csv(WP3 / "luca_external/obs.csv", index_col=0)
    rec = pd.read_csv(WP3 / "luca_external/sample_barcode_reconciliation.csv", index_col=0)
    usable = rec["raw_sample"].astype(str).ne("unresolved")
    obs = obs.loc[usable].copy()
    rec = rec.loc[usable].copy()
    obs["raw_sample"] = rec["raw_sample"].astype(str)
    obs["raw_base_barcode"] = rec["base_barcode"].astype(str)
    samples = sorted(obs["raw_sample"].unique())
    per_sample = {}
    gene_order = []
    for sample in samples:
        path = RAW / f"{sample}_rawcounts.txt.gz"
        with gzip.open(path, "rt") as handle:
            header = [x.strip('"') for x in handle.readline().rstrip("\n").split("\t")]
        wanted_base = set(obs.loc[obs["raw_sample"].eq(sample), "raw_base_barcode"])
        wanted_names = [name for name in header[1:] if name in wanted_base]
        if len(wanted_names) != len(wanted_base):
            raise ValueError(f"Missing raw barcode columns for {sample}")
        frame = pd.read_csv(
            path,
            sep="\t",
            compression="gzip",
            index_col=0,
            usecols=[""] if False else [0] + [header.index(x) for x in wanted_names],
        )
        frame.index = frame.index.astype(str).str.replace('"', "", regex=False)
        frame.columns = [str(x).replace('"', "") for x in frame.columns]
        per_sample[sample] = frame
        gene_order.extend(frame.index.astype(str).tolist())
    genes = sorted(set(gene_order))
    gene_to_union = {gene: i for i, gene in enumerate(genes)}
    chunks, order = [], []
    for sample in samples:
        frame = per_sample[sample]
        part_obs = obs[obs["raw_sample"].eq(sample)]
        bases = part_obs["raw_base_barcode"].tolist()
        matrix = frame.loc[:, bases].to_numpy(dtype=np.int32).T
        aligned = sp.csr_matrix(
            (
                matrix[matrix != 0],
                (
                    np.repeat(np.arange(matrix.shape[0]), (matrix != 0).sum(axis=1)),
                    np.flatnonzero(matrix) % matrix.shape[1],
                ),
            ),
            shape=(matrix.shape[0], len(frame.index)),
        )
        # Align local genes to the union order.
        local_to_union = {gene: gene_to_union[gene] for gene in frame.index}
        coo = aligned.tocoo()
        mapped = np.fromiter(
            (local_to_union[frame.index[j]] for j in coo.col),
            dtype=np.int64,
            count=len(coo.col),
        )
        chunks.append(sp.csr_matrix((coo.data, (coo.row, mapped)), shape=(len(bases), len(genes))))
        order.extend(
            part_obs.assign(cell_order_base=bases).sort_values(
                "cell_order_base", key=lambda s: s.map({b: i for i, b in enumerate(bases)})
            ).index.tolist()
        )
    matrix = sp.vstack(chunks, format="csr")
    # chunks already retain part_obs order, which equals bases order.
    order = []
    for sample in samples:
        order.extend(obs.index[obs["raw_sample"].eq(sample)].tolist())
    obs = obs.loc[order]
    obs.to_csv(OUT / "obs.csv")
    pd.DataFrame({"gene_symbol": genes}).to_csv(OUT / "var.csv", index_label="gene_index")
    sp.save_npz(OUT / "counts_raw.npz", matrix)
    meta = {
        "shape": list(matrix.shape),
        "nnz": int(matrix.nnz),
        "integer": bool(np.allclose(matrix.data, np.rint(matrix.data))),
        "samples": obs["raw_sample"].value_counts().to_dict(),
        "coarse_labels": obs["coarse_label"].value_counts().to_dict(),
        "note": "5,291 cells with unique barcode matches to deposited raw-count samples; unresolved cells excluded",
    }
    (OUT / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
