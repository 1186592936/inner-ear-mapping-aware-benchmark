"""Generate frozen foundation-model embeddings for the cross-tissue audit."""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch


ROOT = pathlib.Path(__file__).resolve().parents[2]
DATA = ROOT / "work/data"
CROSS = DATA / "external_cross_organ"
OUT = ROOT / "work/wp9_cross_tissue"
EMB = OUT / "embeddings"
EMB.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "work/scripts"))
from wp3_embed_utricle import (  # noqa: E402
    geneformer_embeddings,
    resolve_var,
    scgpt_embeddings,
)
from wp9_ncbi_human_mapping import load_ncbi_human_resolution  # noqa: E402


def collapse_columns(
    x: sp.csr_matrix,
    var: pd.DataFrame,
    key_column: str,
    identifier_column: str,
) -> tuple[sp.csr_matrix, pd.DataFrame]:
    codes, uniques = pd.factorize(var[key_column].astype(str), sort=False)
    if (codes < 0).any():
        raise ValueError(f"{key_column}: empty model identifier")
    mapper = sp.csr_matrix(
        (
            np.ones(len(codes), dtype=np.uint8),
            (np.arange(len(codes)), codes),
        ),
        shape=(len(codes), len(uniques)),
    )
    collapsed = (x @ mapper).tocsr()
    new_var = pd.DataFrame(index=pd.Index(uniques, name=var.index.name))
    if identifier_column == "ensembl_id":
        new_var["ensembl_id"] = uniques
        new_var["gene_symbol"] = uniques
    else:
        new_var["gene_symbol"] = uniques
        new_var["ensembl_id"] = ""
    return collapsed, new_var


def prepare_dataset(
    dataset: str, model: str
) -> tuple[sp.csr_matrix, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    resolve_symbol = load_ncbi_human_resolution()
    if dataset == "heart":
        path = CROSS / "hca_subsampled_20k.h5ad"
        adata = ad.read_h5ad(path)
        positions = np.load(OUT / "heart_benchmark_row_positions.npy")
        obs = adata.obs.iloc[positions].copy()
        var = pd.DataFrame(index=adata.var_names.astype(str))
        raw_symbols = adata.var_names.astype(str)
        resolved = [resolve_symbol(symbol) for symbol in raw_symbols]
        var["gene_symbol"] = [
            row["current_symbol"] or row["input_symbol"]
            for row in resolved
        ]
        var["ensembl_id"] = [row["ensembl_id"] for row in resolved]
        x = adata.X[positions].tocsr()
    elif dataset == "pbmc":
        path = CROSS / "pbmc_12039.h5ad"
        adata = ad.read_h5ad(path)
        positions = np.load(OUT / "pbmc_benchmark_row_positions.npy")
        obs = adata.obs.iloc[positions].copy()
        var = pd.DataFrame(index=adata.var_names.astype(str))
        raw_symbols = adata.var.loc[:, "gene_symbols"].astype(str).to_numpy()
        resolved = [resolve_symbol(symbol) for symbol in raw_symbols]
        var["gene_symbol"] = [
            row["current_symbol"] or row["input_symbol"]
            for row in resolved
        ]
        var["ensembl_id"] = adata.var_names.astype(str)
        x = adata.X[positions].tocsr()
    else:
        raise ValueError(dataset)
    if model == "geneformer":
        valid = var["ensembl_id"].astype(str).str.startswith("ENSG")
        x = x[:, valid.to_numpy(bool)].tocsr()
        var = var.loc[valid].copy()
        x, var = collapse_columns(x, var, "ensembl_id", "ensembl_id")
    else:
        x, var = collapse_columns(x, var, "gene_symbol", "gene_symbol")
    var = resolve_var(var)
    if not np.allclose(x.data, np.rint(x.data)):
        raise ValueError(f"{dataset}: expected raw integer counts")
    return x, obs, var, pd.DataFrame(
        {"row_position": positions, "cell_id": obs.index.astype(str)}
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["geneformer", "scgpt"], required=True)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--datasets", nargs="+", default=["heart", "pbmc"])
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    outputs = {}
    for dataset in args.datasets:
        x, obs, var, mapping = prepare_dataset(dataset, args.model)
        prefix = f"wp9_cross_{dataset}_{args.model}"
        if args.model == "geneformer":
            emb, meta = geneformer_embeddings(
                x,
                var,
                obs,
                batch_size=8,
                max_genes=510,
                prefix=prefix,
            )
            settings = {
                "checkpoint": "Geneformer-V2-104M",
                "context_operation": "frozen embedding; maximum 510 ranked gene tokens",
                "pooling": "mean of non-padding model tokens",
                "identifier_policy": "NCBI human exact symbol or unique synonym to current symbol and Ensembl",
            }
        else:
            emb, meta = scgpt_embeddings(
                x,
                var,
                obs,
                batch_size=16,
                max_length=1200,
                n_bins=51,
                prefix=prefix,
            )
            settings = {
                "checkpoint": "scGPT whole-human",
                "context_operation": "frozen embedding; maximum 1,200 tokens",
                "pooling": "class-token representation with L2 normalization",
                "identifier_policy": "NCBI human exact symbol or unique synonym to current symbol",
            }
        if not np.isfinite(emb).all():
            raise ValueError(f"{dataset}/{args.model}: non-finite embedding")
        np.save(EMB / f"{dataset}_{args.model}_embeddings.npy", emb)
        mapping = mapping.assign(
            dataset=dataset,
            model=args.model,
            embedding_row=np.arange(len(mapping)),
        )
        mapping.to_csv(EMB / f"{dataset}_{args.model}_row_manifest.csv", index=False)
        meta["dataset"] = dataset
        meta["model"] = args.model
        meta["settings"] = settings
        meta["raw_integer_counts"] = True
        meta["n_donors_or_batches"] = (
            int(obs["donor"].nunique())
            if "donor" in obs
            else int(obs["batch"].nunique())
        )
        (EMB / f"{dataset}_{args.model}_metadata.json").write_text(
            json.dumps(meta, indent=2), encoding="utf-8"
        )
        outputs[dataset] = meta
        print(json.dumps({"dataset": dataset, "model": args.model, **meta}), flush=True)
    (EMB / f"{args.model}_run_summary.json").write_text(
        json.dumps(outputs, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
