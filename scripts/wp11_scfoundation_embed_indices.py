"""CPU-safe scFoundation embedding for an explicit arbitrary cell-index list."""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from wp11_scfoundation_embed import align_counts, embed_cell, load_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=pathlib.Path, required=True)
    parser.add_argument("--model", type=pathlib.Path, required=True)
    parser.add_argument("--code-dir", type=pathlib.Path, required=True)
    parser.add_argument("--indices-json", type=pathlib.Path, required=True)
    parser.add_argument("--output-dir", type=pathlib.Path, required=True)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    started = time.time()
    indices = np.asarray(json.loads(args.indices_json.read_text()), dtype=np.int32)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    aligned, _, _ = align_counts(args.input_dir, args.code_dir / "OS_scRNA_gene_index.19264.tsv")
    obs = pd.read_csv(args.input_dir / "obs.csv")
    model, config = load_model(args.code_dir, args.model, args.threads)
    output = np.zeros((len(indices), 3072), dtype=np.float32)
    progress = (args.output_dir / "progress.jsonl").open("w", encoding="utf-8")
    for local_idx, global_idx in enumerate(indices):
        cell_started = time.time()
        output[local_idx] = embed_cell(model, config, aligned[int(global_idx)])
        record = {
            "global_index": int(global_idx),
            "local_index": local_idx,
            "cell_id": str(obs.iloc[int(global_idx)].get("observations", "")),
            "seconds": round(time.time() - cell_started, 4),
            "finite": bool(np.isfinite(output[local_idx]).all()),
        }
        progress.write(json.dumps(record) + "\n")
        progress.flush()
        if local_idx == 0 or (local_idx + 1) % 10 == 0 or local_idx + 1 == len(indices):
            print(json.dumps({"event": "progress", **record}), flush=True)
    progress.close()
    np.save(args.output_dir / "indices.npy", indices)
    np.save(args.output_dir / "embeddings_task.npy", output)
    metadata = {
        "cells": len(indices),
        "dimension": 3072,
        "threads": args.threads,
        "elapsed_seconds": round(time.time() - started, 2),
        "all_finite": bool(np.isfinite(output).all()),
    }
    (args.output_dir / "metadata_task.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps({"event": "complete", **metadata}), flush=True)


if __name__ == "__main__":
    main()
