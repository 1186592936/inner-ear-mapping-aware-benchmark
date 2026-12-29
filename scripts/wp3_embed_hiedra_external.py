"""Embed the author-labelled fetal vestibular hair/supporting HIEDRA subset."""

from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch


ROOT = pathlib.Path(__file__).resolve().parents[2]
WP3 = ROOT / "work/wp3"
OUT = WP3 / "hiedra_external"
sys.path.insert(0, str(ROOT / "work/scripts"))
from wp3_embed_utricle import (  # noqa: E402
    geneformer_embeddings,
    resolve_var,
    scgpt_embeddings,
)


def main():
    torch.set_num_threads(min(8, torch.get_num_threads()))
    X = sp.load_npz(OUT / "counts_countlike.npz").tocsr()
    obs = pd.read_csv(OUT / "obs.csv", index_col=0)
    var = pd.read_csv(OUT / "var.csv", index_col=0)
    # The public gEAR object replaces Ensembl identifiers with PSEUDO IDs.
    # Restore Ensembl identifiers only for Geneformer token lookup through a
    # transcriptome-wide, unique human symbol map from the validated Luca
    # object; the original gene symbols and count rows are not changed.
    reference = pd.read_csv(WP3 / "luca_external/var.csv", index_col=0)
    unique_symbol_to_ensembl = {}
    duplicated = set(
        reference["gene_symbol"][
            reference["gene_symbol"].duplicated(keep=False)
        ].astype(str)
    )
    for ensembl, symbol in reference["gene_symbol"].astype(str).items():
        if symbol not in duplicated:
            unique_symbol_to_ensembl[symbol] = str(ensembl)
    var["ensembl_id"] = [
        unique_symbol_to_ensembl.get(str(symbol), "")
        for symbol in var["gene_symbol"]
    ]
    resolved_ensembl = int(var["ensembl_id"].astype(str).str.startswith("ENSG").sum())
    if resolved_ensembl < 10000:
        raise ValueError(f"Insufficient restored Ensembl identifiers: {resolved_ensembl}")
    var = resolve_var(var)
    print(
        json.dumps(
            {
                "restored_ensembl_gene_symbols": resolved_ensembl,
                "original_var_ids_are_pseudo": True,
            }
        ),
        flush=True,
    )
    # The public HIEDRA object is normalized/sparse rather than integer UMI.
    # It was expm1-back-transformed only to provide a positive count-like scale.
    gf, gf_meta = geneformer_embeddings(
        X, var, obs, batch_size=8, max_genes=510, prefix="hiedra_external"
    )
    np.save(OUT / "geneformer_embeddings.npy", gf)
    (OUT / "geneformer_embeddings_metadata.json").write_text(
        json.dumps(gf_meta, indent=2), encoding="utf-8"
    )
    sc, sc_meta = scgpt_embeddings(
        X, var, obs, batch_size=16, max_length=1200, n_bins=51,
        prefix="hiedra_external"
    )
    np.save(OUT / "scgpt_embeddings.npy", sc)
    (OUT / "scgpt_embeddings_metadata.json").write_text(
        json.dumps(sc_meta, indent=2), encoding="utf-8"
    )
    print(json.dumps({"geneformer": gf_meta, "scgpt": sc_meta}, indent=2))


if __name__ == "__main__":
    main()
