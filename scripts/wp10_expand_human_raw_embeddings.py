"""Embed GSE207817 raw UMIs with additional public checkpoints."""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch


ROOT = pathlib.Path(__file__).resolve().parents[2]
DATA = ROOT / "work/data"
RAW = ROOT / "work/wp3/gse207817_raw"
OUT = ROOT / "work/wp10_checkpoint_expansion/embeddings"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "work/scripts"))
from wp3_embed_utricle import (  # noqa: E402
    geneformer_embeddings,
    resolve_var,
    scgpt_embeddings,
)


CONFIGS = {
    "geneformer_v1_10m": {
        "family": "geneformer",
        "model_dir": ROOT / "work/models/Geneformer-V1-10M/Geneformer-V1-10M",
        "token_dictionary": DATA / "Geneformer_gc30M_token_dictionary.pkl",
        "median_dictionary": DATA / "Geneformer_gc30M_gene_median.pkl",
    },
    "geneformer_v2_316m": {
        "family": "geneformer",
        "model_dir": ROOT / "work/models/Geneformer-V2-316M/Geneformer-V2-316M",
        "token_dictionary": DATA / "Geneformer_gc104M_token_dictionary.pkl",
        "median_dictionary": DATA / "Geneformer_gc104M_gene_median.pkl",
    },
    "scgpt_brain": {
        "family": "scgpt",
        "model_dir": ROOT / "work/models/scGPT_brain",
    },
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=sorted(CONFIGS), required=True)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--end-index", type=int, default=0)
    args = parser.parse_args()
    config = CONFIGS[args.model]
    torch.set_num_threads(args.threads)

    x = sp.load_npz(RAW / "counts_raw.npz").tocsr()
    obs = pd.read_csv(RAW / "obs.csv", index_col=0)
    if args.start_index < 0 or args.start_index >= len(obs):
        raise ValueError("start-index outside cell range")
    end_index = (
        len(obs) if args.end_index == 0 else min(args.end_index, len(obs))
    )
    if end_index <= args.start_index:
        raise ValueError("end-index must exceed start-index")
    shard = args.start_index != 0 or end_index != len(obs)
    if shard:
        x = x[args.start_index:end_index].tocsr()
        obs = obs.iloc[args.start_index:end_index].copy()
    raw_var = pd.read_csv(RAW / "var.csv", index_col=0)
    var = pd.DataFrame(
        {
            "gene_symbol": raw_var["gene_symbol"].astype(str).to_numpy(),
            "ensembl_id": raw_var.index.astype(str).to_numpy(),
        },
        index=raw_var.index,
    )
    var = resolve_var(var)
    print(args.model, x.shape, "cells", len(obs), "genes", len(var), flush=True)

    if config["family"] == "geneformer":
        embedding, meta = geneformer_embeddings(
            x,
            var,
            obs,
            batch_size=8,
            max_genes=510,
            prefix=(
                f"wp10_{args.model}_human_raw_shard{args.start_index}_{end_index}"
                if shard
                else f"wp10_{args.model}_human_raw"
            ),
            token_dictionary_path=config["token_dictionary"],
            median_dictionary_path=config["median_dictionary"],
            model_dir=config["model_dir"],
            output_dir=OUT,
        )
    else:
        embedding, meta = scgpt_embeddings(
            x,
            var,
            obs,
            batch_size=16,
            max_length=1200,
            n_bins=51,
            prefix=(
                f"wp10_{args.model}_human_raw_shard{args.start_index}_{end_index}"
                if shard
                else f"wp10_{args.model}_human_raw"
            ),
            model_dir=config["model_dir"],
            output_dir=OUT,
        )
    if not np.isfinite(embedding).all():
        raise ValueError("Non-finite embedding values")
    output_model = (
        f"{args.model}_human1677_shard{args.start_index}_{end_index}"
        if shard
        else f"{args.model}_human1677"
    )
    np.save(OUT / f"{output_model}_embeddings.npy", embedding)
    meta.update(
        {
            "model": args.model,
            "dataset": "GSE207817 raw UMI",
            "n_cells": int(len(obs)),
            "cell_shard": [args.start_index, end_index],
            "n_genes_input": int(x.shape[1]),
            "model_dir": str(config["model_dir"]),
            "source_counts": str(RAW / "counts_raw.npz"),
            "identifier_mapping": "raw GSE207817 gene symbols and Ensembl identifiers",
            "embedding_finite": True,
        }
    )
    (OUT / f"{output_model}_metadata.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
