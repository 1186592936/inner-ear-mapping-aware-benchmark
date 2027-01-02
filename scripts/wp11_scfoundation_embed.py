"""CPU-safe scFoundation inference on the frozen GSE207817 raw-UMI matrix."""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch


ROOT = pathlib.Path(__file__).resolve().parents[2]
DEFAULT_INPUT = ROOT / "work/wp3/gse207817_raw"
DEFAULT_MODEL = ROOT / "work/models/scFoundation/models.ckpt"
DEFAULT_CODE = ROOT / "work/external/scFoundation/model"
DEFAULT_OUTPUT = ROOT / "work/wp11_independent_models/scfoundation/gse207817_raw"


def align_counts(input_dir: pathlib.Path, gene_index: pathlib.Path):
    """Aggregate duplicate symbols and align raw counts to scFoundation genes."""

    matrix = sp.load_npz(input_dir / "counts_raw.npz").tocsr().astype(np.float32)
    var = pd.read_csv(input_dir / "var.csv")
    if "gene_symbol" not in var.columns:
        raise ValueError("var.csv does not contain gene_symbol")
    symbols = var["gene_symbol"].astype(str).str.upper().to_numpy()
    model_genes = pd.read_csv(gene_index, sep="\t")["gene_name"].astype(str).str.upper().tolist()
    positions: dict[str, list[int]] = {}
    for idx, symbol in enumerate(symbols):
        positions.setdefault(symbol, []).append(idx)
    aligned = np.zeros((matrix.shape[0], len(model_genes)), dtype=np.float32)
    found = []
    for target_idx, symbol in enumerate(model_genes):
        source_indices = positions.get(symbol)
        if not source_indices:
            continue
        if len(source_indices) == 1:
            aligned[:, target_idx] = matrix[:, source_indices[0]].toarray().ravel()
        else:
            aligned[:, target_idx] = np.asarray(
                matrix[:, source_indices].sum(axis=1)
            ).ravel()
        found.append(target_idx)
    return aligned, model_genes, np.asarray(found, dtype=np.int32)


def load_model(code_dir: pathlib.Path, checkpoint: pathlib.Path, threads: int):
    """Instantiate the official model on CPU without the code's .cuda() call."""

    sys.path.insert(0, str(code_dir))
    from load import convertconfig
    from pretrainmodels.select_model import select_model

    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    checkpoint_data = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model_data = convertconfig(checkpoint_data["cell"])
    config = model_data["config"]
    config["device"] = "cpu"
    model = select_model(config)
    model.load_state_dict(model_data["model_state_dict"])
    model = model.to("cpu")
    model.eval()
    return model, config


def embed_cell(model, config, raw_row: np.ndarray, target_resolution: float = 4.0):
    """Return the official 2,048-d concatenated cell embedding."""

    total = float(raw_row.sum())
    if total <= 0:
        raise ValueError("Encountered a zero-count cell")
    normalized = np.log1p(raw_row / total * 1.0e4).astype(np.float32)
    values = np.concatenate(
        [
            normalized,
            np.asarray([target_resolution, np.log10(total)], dtype=np.float32),
        ]
    )
    gene_ids = np.arange(values.size, dtype=np.int64)
    gene_x = torch.from_numpy(values).unsqueeze(0)
    labels = gene_x > 0

    # Equivalent to the official load.gatherData on one cell.
    max_num = int(labels.sum().item())
    pad_token_id = int(config["pad_token_id"])
    padded_x = torch.full((1, values.size + max_num), pad_token_id, dtype=gene_x.dtype)
    padded_x[:, : values.size] = gene_x
    padded_ids = torch.full((1, values.size + max_num), pad_token_id, dtype=torch.long)
    padded_ids[:, : values.size] = torch.from_numpy(gene_ids).unsqueeze(0)
    label_score = torch.full((1, values.size + max_num), float("-inf"))
    label_score[:, : values.size] = torch.where(
        labels, torch.ones_like(gene_x), torch.full_like(gene_x, float("-inf"))
    )
    priority = torch.arange(values.size + max_num, 0, -1, dtype=torch.float32) * 20000
    label_score += priority.unsqueeze(0)
    selected = torch.topk(label_score, max_num, dim=1).indices
    x = padded_x.gather(1, selected)
    position_gene_ids = padded_ids.gather(1, selected)
    padding = x == pad_token_id

    with torch.inference_mode():
        x = model.token_emb(torch.unsqueeze(x, 2).float(), output_weight=0)
        x = x + model.pos_emb(position_gene_ids)
        geneemb = model.encoder(x, padding)
        pooled = torch.cat(
            [
                geneemb[:, -1, :],
                geneemb[:, -2, :],
                torch.max(geneemb[:, :-2, :], dim=1).values,
                torch.mean(geneemb[:, :-2, :], dim=1),
            ],
            dim=1,
        )
    return pooled[0].detach().cpu().numpy().astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=pathlib.Path, default=DEFAULT_INPUT)
    parser.add_argument("--model", type=pathlib.Path, default=DEFAULT_MODEL)
    parser.add_argument("--code-dir", type=pathlib.Path, default=DEFAULT_CODE)
    parser.add_argument("--output-dir", type=pathlib.Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int, default=-1)
    parser.add_argument("--threads", type=int, default=24)
    args = parser.parse_args()

    start_time = time.time()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    gene_index = args.code_dir / "OS_scRNA_gene_index.19264.tsv"
    aligned, model_genes, found = align_counts(args.input_dir, gene_index)
    n_cells = aligned.shape[0]
    stop = n_cells if args.stop < 0 else min(args.stop, n_cells)
    if args.start < 0 or args.stop > n_cells or args.start >= stop:
        raise ValueError(f"Invalid range {args.start}:{stop} for {n_cells} cells")
    obs = pd.read_csv(args.input_dir / "obs.csv")
    print(
        json.dumps(
            {
                "event": "prepared",
                "cells": n_cells,
                "range": [args.start, stop],
                "model_genes": len(model_genes),
                "nonzero_gene_vocab_hits": int(found.size),
                "threads": args.threads,
            }
        ),
        flush=True,
    )
    model, config = load_model(args.code_dir, args.model, args.threads)
    print(json.dumps({"event": "model_loaded"}), flush=True)

    embedding_path = args.output_dir / f"embeddings_{args.start}_{stop}.npy"
    embedding_dimension = 3072
    embeddings = np.lib.format.open_memmap(
        embedding_path,
        mode="w+",
        dtype=np.float32,
        shape=(stop - args.start, embedding_dimension),
    )
    progress_path = args.output_dir / f"progress_{args.start}_{stop}.jsonl"
    with progress_path.open("w", encoding="utf-8") as progress:
        for local_idx, global_idx in enumerate(range(args.start, stop)):
            cell_start = time.time()
            embedding = embed_cell(model, config, aligned[global_idx])
            embeddings[local_idx] = embedding
            embeddings.flush()
            record = {
                "global_index": global_idx,
                "cell_id": str(obs.iloc[global_idx].get("observations", global_idx)),
                "seconds": round(time.time() - cell_start, 4),
                "elapsed_seconds": round(time.time() - start_time, 2),
                "finite": bool(np.isfinite(embedding).all()),
            }
            progress.write(json.dumps(record) + "\n")
            progress.flush()
            if local_idx == 0 or (local_idx + 1) % 10 == 0 or global_idx + 1 == stop:
                print(json.dumps({"event": "progress", **record}), flush=True)

    metadata = {
        "dataset": "GSE207817_raw_UMI",
        "model_family": "scFoundation",
        "model_repository": "genbio-ai/scFoundation",
        "model_commit": "cb434153a1acfacd215eefc956ea445f7cc39cc3",
        "checkpoint": "models.ckpt",
        "checkpoint_sha256": "9f40bf324d3d0084c4b288d06f5af4fddd12206e2a3f022551d12e89e33a0ea9",
        "checkpoint_key": "cell",
        "mode": "frozen_cell_embedding",
        "version": "ce",
        "pool_type": "all",
        "target_resolution": 4.0,
        "input_type": "singlecell",
        "pre_normalized": "F",
        "raw_counts": True,
        "model_gene_count": len(model_genes),
        "model_gene_hits": int(found.size),
        "embedding_dimension": embedding_dimension,
        "threads": args.threads,
        "start": args.start,
        "stop": stop,
        "cells_completed": stop - args.start,
        "elapsed_seconds": round(time.time() - start_time, 2),
        "embeddings": str(embedding_path),
        "all_finite": bool(np.isfinite(embeddings).all()),
    }
    metadata_path = args.output_dir / f"metadata_{args.start}_{stop}.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps({"event": "complete", **metadata}), flush=True)


if __name__ == "__main__":
    main()
