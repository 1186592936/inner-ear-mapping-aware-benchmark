"""Generate frozen Geneformer and scGPT embeddings for the adult Luca cohort."""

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
OUT = WP3 / "luca_external"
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
    var = resolve_var(pd.read_csv(OUT / "var.csv", index_col=0))
    if not np.allclose(X.data, np.rint(X.data)):
        raise ValueError("Prepared Luca matrix is not integer count-like")
    print(
        "Luca external",
        X.shape,
        X.nnz,
        "resolved Ensembl",
        int(var["_ensembl"].str.startswith("ENSG").sum()),
        flush=True,
    )
    gf, gf_meta = geneformer_embeddings(
        X, var, obs, batch_size=8, max_genes=510, prefix="luca_external"
    )
    np.save(OUT / "geneformer_embeddings.npy", gf)
    (OUT / "geneformer_embeddings_metadata.json").write_text(
        json.dumps(gf_meta, indent=2), encoding="utf-8"
    )
    sc, sc_meta = scgpt_embeddings(
        X,
        var,
        obs,
        batch_size=16,
        max_length=1200,
        n_bins=51,
        prefix="luca_external",
    )
    np.save(OUT / "scgpt_embeddings.npy", sc)
    (OUT / "scgpt_embeddings_metadata.json").write_text(
        json.dumps(sc_meta, indent=2), encoding="utf-8"
    )
    print(json.dumps({"geneformer": gf_meta, "scgpt": sc_meta}, indent=2))


if __name__ == "__main__":
    main()
