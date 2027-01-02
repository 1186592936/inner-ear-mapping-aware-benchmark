"""Merge completed original shards and balanced resume tasks for scFoundation."""

from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-cells", type=int, required=True)
    parser.add_argument("--completed-from", type=pathlib.Path, required=True)
    parser.add_argument("--tasks-from", type=pathlib.Path, required=True)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    parser.add_argument("--dataset", required=True)
    args = parser.parse_args()
    merged = np.zeros((args.n_cells, 3072), dtype=np.float32)
    assigned = np.zeros(args.n_cells, dtype=bool)
    for directory in sorted(args.completed_from.iterdir()):
        progress = next(directory.glob("progress_*.jsonl"), None)
        array_path = next(directory.glob("embeddings_*.npy"), None)
        if progress is None or array_path is None:
            continue
        records = [json.loads(line) for line in progress.open(encoding="utf-8") if line.strip()]
        array = np.load(array_path)
        for local_idx, record in enumerate(records):
            global_idx = int(record["global_index"])
            merged[global_idx] = array[local_idx]
            assigned[global_idx] = True
    for directory in sorted(args.tasks_from.glob("task_*")):
        indices_path = directory / "indices.npy"
        array_path = directory / "embeddings_task.npy"
        if not indices_path.exists() or not array_path.exists():
            continue
        indices = np.load(indices_path)
        array = np.load(array_path)
        for global_idx, value in zip(indices, array):
            merged[int(global_idx)] = value
            assigned[int(global_idx)] = True
    if not assigned.all() or not np.isfinite(merged).all():
        missing = np.flatnonzero(~assigned)
        raise ValueError(f"Incomplete merge: assigned={assigned.sum()}/{args.n_cells}; missing={missing[:20]}")
    args.output.mkdir(parents=True, exist_ok=True)
    np.save(args.output / "embeddings.npy", merged)
    metadata = {
        "dataset": args.dataset,
        "model_family": "scFoundation",
        "model_repository": "genbio-ai/scFoundation",
        "model_commit": "cb434153a1acfacd215eefc956ea445f7cc39cc3",
        "checkpoint_sha256": "9f40bf324d3d0084c4b288d06f5af4fddd12206e2a3f022551d12e89e33a0ea9",
        "embedding_dimension": 3072,
        "cells": args.n_cells,
        "all_finite": True,
        "embeddings": str(args.output / "embeddings.npy"),
    }
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
