"""Merge completed scFoundation CPU shards in original cell order."""

from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np


ROOT = pathlib.Path(__file__).resolve().parents[2]
BASE = ROOT / "work/wp11_independent_models/scfoundation/gse207817_raw_parallel"
OUT = ROOT / "work/wp11_independent_models/scfoundation/gse207817_raw"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--n-cells", type=int, default=1677)
    parser.add_argument("--dimension", type=int, default=3072)
    parser.add_argument("--base", type=pathlib.Path, default=BASE)
    parser.add_argument("--output", type=pathlib.Path, default=OUT)
    parser.add_argument("--dataset", default="GSE207817_raw_UMI")
    args = parser.parse_args()
    bounds = [round(i * args.n_cells / args.workers) for i in range(args.workers + 1)]
    parts = []
    shard_metadata = []
    for worker in range(args.workers):
        start, stop = bounds[worker], bounds[worker + 1]
        directory = args.base / f"shard_{worker:02d}_{start}_{stop}"
        metadata_path = directory / f"metadata_{start}_{stop}.json"
        if not metadata_path.exists():
            raise FileNotFoundError(metadata_path)
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if not metadata.get("all_finite") or metadata.get("cells_completed") != stop - start:
            raise ValueError(f"Incomplete shard {worker}")
        array = np.load(directory / f"embeddings_{start}_{stop}.npy")
        if array.shape != (stop - start, args.dimension):
            raise ValueError(f"Unexpected shard shape {array.shape}")
        parts.append(array)
        shard_metadata.append(metadata)
    merged = np.concatenate(parts, axis=0)
    if merged.shape != (args.n_cells, args.dimension) or not np.isfinite(merged).all():
        raise ValueError("Merged scFoundation embedding matrix failed validation")
    args.output.mkdir(parents=True, exist_ok=True)
    np.save(args.output / "embeddings.npy", merged)
    result = {
        "dataset": args.dataset,
        "model_family": "scFoundation",
        "model_repository": "genbio-ai/scFoundation",
        "model_commit": "cb434153a1acfacd215eefc956ea445f7cc39cc3",
        "checkpoint_sha256": "9f40bf324d3d0084c4b288d06f5af4fddd12206e2a3f022551d12e89e33a0ea9",
        "embedding_dimension": args.dimension,
        "cells": args.n_cells,
        "workers": args.workers,
        "threads_per_worker": 2,
        "shards": shard_metadata,
        "all_finite": True,
        "embeddings": str(args.output / "embeddings.npy"),
    }
    (args.output / "metadata.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "shards"}, indent=2))


if __name__ == "__main__":
    main()
