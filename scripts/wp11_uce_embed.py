"""CPU-safe official UCE 4-layer inference with Helical public mirror assets."""

from __future__ import annotations

import argparse
import importlib.util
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
DEFAULT_ASSETS = ROOT / "work/models/UCE_helical/uce"
DEFAULT_MODEL_CLASS = (
    ROOT
    / "work/external/helical_wheel_extracted/helical/models/uce/uce_model.py"
)
DEFAULT_OUTPUT = ROOT / "work/wp11_independent_models/uce/gse207817_raw"


def sha256(path):
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_transformer_class(path: pathlib.Path):
    spec = importlib.util.spec_from_file_location("uce_model_local", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.TransformerModel


def aggregate_unique_symbols(input_dir):
    matrix = sp.load_npz(input_dir / "counts_raw.npz").tocsr().astype(np.float32)
    var = pd.read_csv(input_dir / "var.csv")
    symbols = var["gene_symbol"].astype(str).str.upper().to_numpy()
    unique, inverse = np.unique(symbols, return_inverse=True)
    aggregate = sp.csr_matrix(
        (np.ones(len(symbols), dtype=np.float32), (np.arange(len(symbols)), inverse)),
        shape=(len(symbols), len(unique)),
    )
    aligned = (matrix @ aggregate).tocsr()
    return aligned, unique


def prepare_assets(assets_dir, aligned, symbols):
    gene_embeddings = torch.load(
        assets_dir
        / "protein_embeddings"
        / "Homo_sapiens.GRCh38.gene_symbol_to_embedding_ESM2.pt",
        map_location="cpu",
        weights_only=True,
    )
    all_genes = list(gene_embeddings.keys())
    all_genes_lower = [gene.lower() for gene in all_genes]
    gene_to_index = {gene: index for index, gene in enumerate(all_genes_lower)}
    offsets = json.loads((assets_dir / "species_offsets.json").read_text())
    offset = int(offsets["human"])
    keep = np.asarray([symbol.lower() in gene_to_index for symbol in symbols])
    filtered_symbols = symbols[keep]
    counts = aligned[:, keep].tocsr()
    pe_indices = torch.tensor(
        [gene_to_index[symbol.lower()] + offset for symbol in filtered_symbols],
        dtype=torch.long,
    )
    chrom_table = pd.read_csv(assets_dir / "species_chrom.csv")
    chrom_table["spec_chrom"] = pd.Categorical(
        chrom_table["species"] + "_" + chrom_table["chromosome"]
    )
    human = chrom_table[chrom_table["species"] == "human"].set_index("gene_symbol")
    match = human.loc[list(filtered_symbols)]
    chroms = match["spec_chrom"].cat.codes
    starts = match["start"].to_numpy()
    return counts, filtered_symbols, pe_indices, chroms, starts


def sample_cell(counts_row, pe_indices, chroms, starts, pad_length=1536, sample_size=1024):
    counts = torch.tensor(np.asarray(counts_row).ravel()).unsqueeze(0)
    weights = torch.log1p(counts)
    weight_sum = torch.sum(weights)
    if weight_sum == 0:
        weights = torch.ones_like(weights) / len(weights)
    else:
        weights = weights / weight_sum
    weights_np = weights[0].numpy()
    weights_np = weights_np / weights_np.sum()
    generator = np.random.default_rng(seed=42)
    choice_idx = generator.choice(
        np.arange(len(weights_np)),
        size=sample_size,
        p=weights_np,
        replace=True,
    )
    chosen_chrom = chroms.iloc[choice_idx]
    choice_idx = choice_idx[np.argsort(chosen_chrom)]
    new_chrom = chroms.iloc[choice_idx]
    chosen_starts = starts[choice_idx]
    ordered = np.full((pad_length,), 3, dtype=np.int64)
    i = 1
    unique_chroms = np.unique(new_chrom)
    generator.shuffle(unique_chroms)
    for chrom in unique_chroms:
        ordered[i] = int(chrom) + 143574
        i += 1
        loc = np.where(new_chrom == chrom)[0]
        sort_by_start = np.argsort(chosen_starts[loc])
        to_add = choice_idx[loc[sort_by_start]]
        ordered[i : i + len(to_add)] = pe_indices[to_add].numpy()
        i += len(to_add)
        ordered[i] = 2
        i += 1
    mask = np.zeros(pad_length, dtype=np.float32)
    mask[:i] = 1
    ordered[i:] = 0
    return ordered, mask, i


def load_model(assets_dir, model_class, threads):
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    model = model_class(
        token_dim=5120,
        d_model=1280,
        nhead=20,
        d_hid=5120,
        nlayers=4,
        dropout=0.05,
        output_dim=1280,
    )
    empty = torch.zeros(145469, 5120)
    model.pe_embedding = torch.nn.Embedding.from_pretrained(empty)
    state = torch.load(
        assets_dir / "4layer_model.torch",
        map_location="cpu",
        weights_only=True,
    )
    model.load_state_dict(state, strict=True)
    token_embeddings = torch.load(
        assets_dir / "all_tokens.torch",
        map_location="cpu",
        weights_only=True,
    )
    if token_embeddings.shape[0] == 143574:
        torch.manual_seed(23)
        chrom = torch.normal(mean=0, std=1, size=(1895, 5120))
        token_embeddings = torch.vstack((token_embeddings, chrom))
    if token_embeddings.shape != (145469, 5120):
        raise ValueError(f"Unexpected token tensor shape {token_embeddings.shape}")
    token_embeddings.requires_grad = False
    model.pe_embedding = torch.nn.Embedding.from_pretrained(token_embeddings)
    model.eval()
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=pathlib.Path, default=DEFAULT_INPUT)
    parser.add_argument("--assets-dir", type=pathlib.Path, default=DEFAULT_ASSETS)
    parser.add_argument("--model-class", type=pathlib.Path, default=DEFAULT_MODEL_CLASS)
    parser.add_argument("--output-dir", type=pathlib.Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int, default=-1)
    parser.add_argument("--threads", type=int, default=24)
    args = parser.parse_args()

    started = time.time()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    aligned, symbols = aggregate_unique_symbols(args.input_dir)
    counts, filtered_symbols, pe_indices, chroms, starts = prepare_assets(
        args.assets_dir, aligned, symbols
    )
    n_cells = counts.shape[0]
    stop = n_cells if args.stop < 0 else min(args.stop, n_cells)
    if args.start < 0 or args.stop > n_cells or args.start >= stop:
        raise ValueError("Invalid cell range")
    obs = pd.read_csv(args.input_dir / "obs.csv")
    print(
        json.dumps(
            {
                "event": "prepared",
                "cells": n_cells,
                "range": [args.start, stop],
                "unique_symbols": len(symbols),
                "uce_visible_genes": len(filtered_symbols),
                "threads": args.threads,
            }
        ),
        flush=True,
    )
    model_class = load_transformer_class(args.model_class)
    model = load_model(args.assets_dir, model_class, args.threads)
    print(json.dumps({"event": "model_loaded"}), flush=True)

    embeddings = np.lib.format.open_memmap(
        args.output_dir / f"embeddings_{args.start}_{stop}.npy",
        mode="w+",
        dtype=np.float32,
        shape=(stop - args.start, 1280),
    )
    progress = (args.output_dir / f"progress_{args.start}_{stop}.jsonl").open(
        "w", encoding="utf-8"
    )
    for local_index, global_index in enumerate(range(args.start, stop)):
        cell_started = time.time()
        tokens, mask, length = sample_cell(
            counts[global_index].toarray().ravel(),
            pe_indices,
            chroms,
            starts,
        )
        with torch.inference_mode():
            sentence = torch.from_numpy(tokens).unsqueeze(1).long()
            embeddings_tokens = model.pe_embedding(sentence)
            embeddings_tokens = torch.nn.functional.normalize(
                embeddings_tokens, dim=2
            )
            _, cell_embedding = model.forward(
                embeddings_tokens,
                mask=torch.from_numpy(mask).unsqueeze(0),
            )
        array = cell_embedding[0].detach().cpu().numpy().astype(np.float32)
        embeddings[local_index] = array
        embeddings.flush()
        record = {
            "global_index": global_index,
            "seconds": round(time.time() - cell_started, 4),
            "elapsed_seconds": round(time.time() - started, 2),
            "sequence_length": length,
            "finite": bool(np.isfinite(array).all()),
        }
        progress.write(json.dumps(record) + "\n")
        progress.flush()
        if local_index == 0 or (local_index + 1) % 10 == 0 or global_index + 1 == stop:
            print(json.dumps({"event": "progress", **record}), flush=True)
    progress.close()
    metadata = {
        "dataset": "GSE207817_raw_UMI",
        "model_family": "UCE",
        "model_name": "4layer_model",
        "model_assets": "Helical public S3 mirror of official UCE assets",
        "model_sha256": sha256(args.assets_dir / "4layer_model.torch"),
        "token_file": "all_tokens.torch",
        "token_sha256": sha256(args.assets_dir / "all_tokens.torch"),
        "species_chrom_sha256": sha256(args.assets_dir / "species_chrom.csv"),
        "protein_embedding_sha256": sha256(
            args.assets_dir
            / "protein_embeddings"
            / "Homo_sapiens.GRCh38.gene_symbol_to_embedding_ESM2.pt"
        ),
        "mode": "frozen_official_CLS_embedding",
        "embedding_dimension": 1280,
        "pad_length": 1536,
        "sample_size": 1024,
        "sampling_seed": 42,
        "uce_visible_genes": len(filtered_symbols),
        "threads": args.threads,
        "start": args.start,
        "stop": stop,
        "cells_completed": stop - args.start,
        "elapsed_seconds": round(time.time() - started, 2),
        "all_finite": bool(np.isfinite(embeddings).all()),
    }
    (args.output_dir / f"metadata_{args.start}_{stop}.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(json.dumps({"event": "complete", **metadata}), flush=True)


if __name__ == "__main__":
    main()
