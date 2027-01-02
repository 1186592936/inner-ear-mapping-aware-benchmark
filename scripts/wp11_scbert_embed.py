"""CPU-safe frozen scBERT inference on the GSE207817 raw-UMI matrix."""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch


ROOT = pathlib.Path(__file__).resolve().parents[2]
DEFAULT_INPUT = ROOT / "work/wp3/gse207817_raw"
DEFAULT_MODEL = ROOT / "work/models/scBERT_pretrained/panglao_pretrain.pth"
DEFAULT_CODE = ROOT / "work/external/scBERT"
DEFAULT_VOCAB = ROOT / "work/models/cape_scbert/vocab.json"
DEFAULT_OUTPUT = ROOT / "work/wp11_independent_models/scbert/gse207817_raw"


def align_counts(input_dir: pathlib.Path, vocab_path: pathlib.Path):
    matrix = sp.load_npz(input_dir / "counts_raw.npz").tocsr().astype(np.float32)
    var = pd.read_csv(input_dir / "var.csv")
    symbols = var["gene_symbol"].astype(str).str.upper().to_numpy()
    positions: dict[str, list[int]] = {}
    for idx, symbol in enumerate(symbols):
        positions.setdefault(symbol, []).append(idx)
    vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
    ordered = sorted(vocab.items(), key=lambda item: int(item[1]))
    aligned = np.zeros((matrix.shape[0], len(ordered)), dtype=np.float32)
    found = []
    for target_idx, (gene, _) in enumerate(ordered):
        source_indices = positions.get(gene.upper())
        if not source_indices:
            continue
        if len(source_indices) == 1:
            aligned[:, target_idx] = matrix[:, source_indices[0]].toarray().ravel()
        else:
            aligned[:, target_idx] = np.asarray(
                matrix[:, source_indices].sum(axis=1)
            ).ravel()
        found.append(target_idx)
    return aligned, [gene for gene, _ in ordered], np.asarray(found, dtype=np.int32)


def load_model(code_dir: pathlib.Path, checkpoint: pathlib.Path, threads: int):
    # scBERT pins torch 1.8. In the current runtime torch.qr exists only as a
    # function that raises. Route the legacy call to the exact modern API.
    torch.qr = lambda a, some=True: torch.linalg.qr(
        a, mode="reduced" if some else "complete"
    )
    sys.path.insert(0, str(code_dir))
    from performer_pytorch import PerformerLM

    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    # The upstream constructor loads a Gene2Vec initialization from
    # ../data/gene2vec_16906.npy. The released checkpoint contains the trained
    # pos_emb.emb.weight tensor and replaces every constructor value during
    # load_state_dict. Supply a correctly shaped zero sentinel only when the
    # optional initialization file is absent, then restore the working folder.
    init_dir = code_dir.parent / "data"
    init_dir.mkdir(parents=True, exist_ok=True)
    init_path = init_dir / "gene2vec_16906.npy"
    if not init_path.exists():
        np.save(init_path, np.zeros((16906, 200), dtype=np.float32))
    previous = pathlib.Path.cwd()
    try:
        os.chdir(code_dir)
        model = PerformerLM(
            num_tokens=7,
            dim=200,
            depth=6,
            max_seq_len=16907,
            heads=10,
            local_attn_heads=0,
            g2v_position_emb=True,
        )
    finally:
        os.chdir(previous)
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


def tokenize(raw_rows: np.ndarray) -> torch.Tensor:
    totals = raw_rows.sum(axis=1, keepdims=True)
    if (totals <= 0).any():
        raise ValueError("Encountered a zero-count cell")
    normalized = np.log1p(raw_rows / totals * 1.0e4) / np.log(2.0)
    tokens = np.floor(normalized).clip(0, 5).astype(np.int64)
    cls = np.zeros((tokens.shape[0], 1), dtype=np.int64)
    return torch.from_numpy(np.concatenate([tokens, cls], axis=1))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=pathlib.Path, default=DEFAULT_INPUT)
    parser.add_argument("--model", type=pathlib.Path, default=DEFAULT_MODEL)
    parser.add_argument("--code-dir", type=pathlib.Path, default=DEFAULT_CODE)
    parser.add_argument("--vocab", type=pathlib.Path, default=DEFAULT_VOCAB)
    parser.add_argument("--output-dir", type=pathlib.Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int, default=-1)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--threads", type=int, default=24)
    args = parser.parse_args()

    start_time = time.time()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    aligned, genes, found = align_counts(args.input_dir, args.vocab)
    n_cells, vocab_size = aligned.shape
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
                "vocab_size": vocab_size,
                "nonzero_gene_vocab_hits": int(found.size),
                "batch_size": args.batch_size,
                "threads": args.threads,
            }
        ),
        flush=True,
    )
    model = load_model(args.code_dir, args.model, args.threads)
    print(json.dumps({"event": "model_loaded"}), flush=True)

    embedding_dimension = 400
    embedding_path = args.output_dir / f"embeddings_{args.start}_{stop}.npy"
    embeddings = np.lib.format.open_memmap(
        embedding_path,
        mode="w+",
        dtype=np.float32,
        shape=(stop - args.start, embedding_dimension),
    )
    progress_path = args.output_dir / f"progress_{args.start}_{stop}.jsonl"
    with progress_path.open("w", encoding="utf-8") as progress:
        for batch_start in range(args.start, stop, args.batch_size):
            batch_stop = min(batch_start + args.batch_size, stop)
            cell_start = time.time()
            tokens = tokenize(aligned[batch_start:batch_stop])
            with torch.inference_mode():
                encoded = model(tokens, return_encodings=True)
                gene_mean = encoded[:, :-1, :].mean(dim=1)
                cls_encoding = encoded[:, -1, :]
                pooled = torch.cat([gene_mean, cls_encoding], dim=1)
            array = pooled.detach().cpu().numpy().astype(np.float32)
            embeddings[batch_start - args.start : batch_stop - args.start] = array
            embeddings.flush()
            record = {
                "range": [batch_start, batch_stop],
                "seconds": round(time.time() - cell_start, 4),
                "elapsed_seconds": round(time.time() - start_time, 2),
                "finite": bool(np.isfinite(array).all()),
            }
            progress.write(json.dumps(record) + "\n")
            progress.flush()
            print(json.dumps({"event": "progress", **record}), flush=True)

    metadata = {
        "dataset": "GSE207817_raw_UMI",
        "model_family": "scBERT",
        "model_repository": "btraven/scbert-panglao-pretrain",
        "model_commit": "cbf8b4eb68bb3a17dce9aad7250b5d027fe1f2b6",
        "checkpoint": "panglao_pretrain.pth",
        "checkpoint_sha256": "aa27109136580b24a1b985f63d0ba31f22490d09e71b13d1793cbff38619dfe3",
        "vocabulary_repository": "kaichenxu/cape_scbert",
        "vocabulary_commit": "88256813cc7cdd241c02798c35b6477369f883c0",
        "vocabulary_sha256": "to_be_recorded",
        "mode": "frozen_encoder_embedding",
        "tokenization": "floor(log2(1 + count/total*1e4)), clipped 0..5, appended CLS token 0",
        "pooling": "concatenate mean over 16,906 gene-token encodings with final CLS encoding",
        "embedding_dimension": embedding_dimension,
        "batch_size": args.batch_size,
        "threads": args.threads,
        "start": args.start,
        "stop": stop,
        "cells_completed": stop - args.start,
        "elapsed_seconds": round(time.time() - start_time, 2),
        "embeddings": str(embedding_path),
        "all_finite": bool(np.isfinite(embeddings).all()),
    }
    import hashlib

    metadata["vocabulary_sha256"] = hashlib.sha256(args.vocab.read_bytes()).hexdigest()
    metadata_path = args.output_dir / f"metadata_{args.start}_{stop}.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps({"event": "complete", **metadata}), flush=True)


if __name__ == "__main__":
    main()
