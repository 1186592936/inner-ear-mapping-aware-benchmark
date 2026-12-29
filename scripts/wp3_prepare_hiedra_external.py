"""Prepare author-labelled fetal vestibular hair/supporting cells from HIEDRA."""

from __future__ import annotations

import hashlib
import json
import pathlib

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp


ROOT = pathlib.Path(__file__).resolve().parents[2]
SOURCE = ROOT / "work/wp3/human_fetal_vestibular_HIEDRA_eb81d6ce.h5ad"
OUT = ROOT / "work/wp3/hiedra_external"
OUT.mkdir(parents=True, exist_ok=True)


def main():
    adata = ad.read_h5ad(SOURCE, backed="r")
    obs = adata.obs.copy()
    obs.index = obs.index.astype(str)
    keep = obs["Annotation"].astype(str).isin(
        [
            "Vestibular hair cells",
            "Vestibular otolith supporting cells",
            "Vestibular ampulla supporting cells",
        ]
    )
    selected = obs.loc[keep].copy()
    selected["coarse_label"] = np.where(
        selected["Annotation"].eq("Vestibular hair cells"),
        "Hair",
        "Supporting",
    )
    selected.to_csv(OUT / "obs.csv")
    var = adata.var.copy()
    var.index = var.index.astype(str)
    var.to_csv(OUT / "var.csv")
    indices = np.flatnonzero(keep.to_numpy())
    matrix = adata.X[indices].tocsr().astype(np.float32)
    matrix.data = np.expm1(matrix.data).astype(np.float32)
    sp.save_npz(OUT / "counts_countlike.npz", matrix)
    summary = {
        "source": str(SOURCE.relative_to(ROOT)),
        "source_bytes": SOURCE.stat().st_size,
        "source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        "source_full_shape": [int(adata.shape[0]), int(adata.shape[1])],
        "analysis_subset_shape": list(matrix.shape),
        "nnz": int(matrix.nnz),
        "selection": (
            "Author Annotation in Vestibular hair cells, Vestibular otolith "
            "supporting cells, Vestibular ampulla supporting cells"
        ),
        "coarse_labels": selected["coarse_label"].value_counts().to_dict(),
        "fetal_age": selected["Fetal_Age"].astype(str).value_counts().to_dict(),
        "annotation": selected["Annotation"].astype(str).value_counts().to_dict(),
        "x_preprocess": "expm1 back-transform of sparse stored values",
    }
    (OUT / "metadata.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
