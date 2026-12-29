"""Prepare the validated Luca/Dabdoub adult human utricle external cohort."""

from __future__ import annotations

import hashlib
import json
import pathlib

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp


ROOT = pathlib.Path(__file__).resolve().parents[2]
WP3 = ROOT / "work/wp3"
SOURCE = WP3 / "human_utricle_luca_dabdoub_integrated_425abe1b.h5ad"
OUT = WP3 / "luca_external"
OUT.mkdir(parents=True, exist_ok=True)


def main():
    adata = ad.read_h5ad(SOURCE, backed="r")
    obs = adata.obs.copy()
    var = adata.var.copy()
    obs.index = obs.index.astype(str)
    var.index = var.index.astype(str)
    obs["author_celltype"] = obs["celltype"].astype(str)
    obs["coarse_label"] = np.where(
        obs["author_celltype"].isin(["Type1-HC", "Type2-HC"]),
        "Hair",
        "Supporting",
    )
    if obs["author_celltype"].eq("").any() or obs["author_celltype"].eq("nan").any():
        raise ValueError("Missing author cell type")
    obs.to_csv(OUT / "obs.csv")
    var.to_csv(OUT / "var.csv")

    chunks = []
    for start in range(0, adata.n_obs, 256):
        block = np.asarray(
            adata.X[start : min(start + 256, adata.n_obs)], dtype=np.float32
        )
        # The integrated H5AD stores log1p-normalized values. Back-transform
        # only for count-like model/scVI input, matching the disclosed WP3
        # processed-matrix limitation and preserving zeros exactly.
        nz = block != 0
        block[nz] = np.expm1(block[nz])
        chunks.append(sp.csr_matrix(block))
    matrix = sp.vstack(chunks, format="csr")
    sp.save_npz(OUT / "counts_countlike.npz", matrix)
    data = matrix.data
    summary = {
        "source": str(SOURCE.relative_to(ROOT)),
        "source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        "shape": list(matrix.shape),
        "nnz": int(matrix.nnz),
        "x_preprocess": "expm1 back-transform of stored log1p-normalized values",
        "x_min": float(data.min()),
        "x_max": float(data.max()),
        "author_celltypes": obs["author_celltype"].value_counts().to_dict(),
        "coarse_labels": obs["coarse_label"].value_counts().to_dict(),
        "groups": obs["group"].astype(str).value_counts().to_dict(),
        "group_by_coarse": pd.crosstab(
            obs["group"].astype(str), obs["coarse_label"]
        ).to_dict(),
        "sample_hierarchy_note": (
            "The gEAR merged obs provides group (Time0/Control/Treated) but "
            "no private patient identifier. The separately audited official "
            "supplement, transparent peer-review file and GEO primary-sample "
            "records support an operational one-specimen/one-donor-proxy "
            "mapping for the three uniquely reconciled labeled specimens."
        ),
    }
    (OUT / "metadata.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
