"""Merge ordered GSE207817 embedding shards and verify row identity."""

from __future__ import annotations

import json
import pathlib

import numpy as np
import pandas as pd


ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "work/wp10_checkpoint_expansion/embeddings"
RAW = ROOT / "work/wp3/gse207817_raw/obs.csv"


def main() -> None:
    obs = pd.read_csv(RAW, index_col=0)
    model = "geneformer_v2_316m"
    shards = [(0, 559), (559, 1118), (1118, 1677)]
    arrays = []
    cell_ids = []
    for start, end in shards:
        stem = f"{model}_human1677_shard{start}_{end}"
        array = np.load(OUT / f"{stem}_embeddings.npy")
        metadata = json.loads(
            (OUT / f"{stem}_metadata.json").read_text(encoding="utf-8")
        )
        if metadata["cell_shard"] != [start, end] or len(array) != end - start:
            raise ValueError(f"Invalid shard {start}-{end}")
        if not np.isfinite(array).all():
            raise ValueError(f"Non-finite shard {start}-{end}")
        arrays.append(array)
        cell_ids.extend(obs.index[start:end].astype(str))
    merged = np.vstack(arrays)
    if cell_ids != obs.index.astype(str).tolist():
        raise ValueError("Cell order mismatch after shard merge")
    if merged.shape != (1677, 1152):
        raise ValueError(f"Unexpected merged shape {merged.shape}")
    np.save(OUT / f"{model}_human1677_embeddings.npy", merged)
    base = json.loads(
        (OUT / f"{model}_human1677_shard0_559_metadata.json").read_text(
            encoding="utf-8"
        )
    )
    base.update(
        {
            "n_cells": 1677,
            "shape": list(merged.shape),
            "cell_shard": [0, 1677],
            "merged_shards": [[0, 559], [559, 1118], [1118, 1677]],
            "embedding_finite": bool(np.isfinite(merged).all()),
            "elapsed_s": None,
            "elapsed_note": "shards ran concurrently; total wall time was not additive",
        }
    )
    (OUT / f"{model}_human1677_metadata.json").write_text(
        json.dumps(base, indent=2), encoding="utf-8"
    )
    print(json.dumps(base, indent=2))


if __name__ == "__main__":
    main()
