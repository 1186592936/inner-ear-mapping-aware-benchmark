"""Merge completed UCE CPU shards in original cell order."""

from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--n-cells", type=int, default=1677)
    parser.add_argument("--base", type=pathlib.Path, required=True)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    parser.add_argument("--dataset", default="GSE207817_raw_UMI")
    args = parser.parse_args()
    bounds = [round(i * args.n_cells / args.workers) for i in range(args.workers + 1)]
    parts, shards = [], []
    for worker in range(args.workers):
        start, stop = bounds[worker], bounds[worker + 1]
        shard = args.base / f"shard_{worker:02d}_{start}_{stop}"
        metadata_path = shard / f"metadata_{start}_{stop}.json"
        if not metadata_path.exists():
            raise FileNotFoundError(metadata_path)
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if not metadata.get("all_finite") or metadata.get("cells_completed") != stop - start:
            raise ValueError(f"Incomplete shard {worker}")
        array = np.load(shard / f"embeddings_{start}_{stop}.npy")
        if array.shape != (stop - start, 1280):
            raise ValueError(f"Unexpected shape {array.shape}")
        parts.append(array)
        shards.append(metadata)
    merged = np.concatenate(parts, axis=0)
    if merged.shape != (args.n_cells, 1280) or not np.isfinite(merged).all():
        raise ValueError("Merged UCE matrix invalid")
    args.output.mkdir(parents=True, exist_ok=True)
    np.save(args.output / "embeddings.npy", merged)
    result = {
        "dataset": args.dataset,
        "model_family": "UCE",
        "model_name": "4layer_model",
        "model_assets": "Helical public S3 mirror of official UCE assets",
        "model_sha256": shards[0]["model_sha256"],
        "token_sha256": shards[0]["token_sha256"],
        "protein_embedding_sha256": shards[0]["protein_embedding_sha256"],
        "embedding_dimension": 1280,
        "cells": args.n_cells,
        "workers": args.workers,
        "threads_per_worker": shards[0]["threads"],
        "shards": shards,
        "all_finite": True,
        "embeddings": str(args.output / "embeddings.npy"),
    }
    (args.output / "metadata.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "shards"}, indent=2))


if __name__ == "__main__":
    main()
