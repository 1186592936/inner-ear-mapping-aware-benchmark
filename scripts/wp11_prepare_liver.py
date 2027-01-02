"""Freeze the third full-transcriptome tissue: human liver, 8,444 cells."""

from __future__ import annotations

import hashlib
import json
import pathlib
import pickle

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch


ROOT = pathlib.Path(__file__).resolve().parents[2]
SOURCE = ROOT / "work/data/external_cross_organ/liver_macparland_8444.h5ad"
OUT = ROOT / "work/wp11_independent_models/third_tissue_liver"
SEED = 20261231
CAP_PER_CLASS = 100


def sha256(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def balanced_sample(obs: pd.DataFrame, label: str, donor: str) -> pd.Index:
    rng = np.random.default_rng(SEED)
    chosen = []
    for _, part in obs.groupby(label):
        donor_lists = []
        for _, donor_part in part.groupby(donor):
            indices = donor_part.index.to_numpy()
            donor_lists.append(list(rng.permutation(indices)))
        selected = []
        while len(selected) < min(CAP_PER_CLASS, len(part)):
            advanced = False
            for donor_list in donor_lists:
                if donor_list and len(selected) < CAP_PER_CLASS:
                    selected.append(donor_list.pop(0))
                    advanced = True
            if not advanced:
                break
        chosen.extend(selected)
    return pd.Index(chosen)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    adata = ad.read_h5ad(SOURCE)
    if adata.raw is None:
        raise ValueError("Liver H5AD has no raw count layer")
    counts = adata.raw.X.tocsr().astype(np.int32)
    counts.sum_duplicates()
    if not np.allclose(counts.data, np.rint(counts.data)):
        raise ValueError("Liver raw matrix is not integer count-like")

    raw_var = adata.raw.var.copy()
    symbols = raw_var["feature_name"].astype(str).to_numpy()
    var = pd.DataFrame(
        {
            "ensembl_id": adata.raw.var_names.astype(str),
            "gene_symbol": symbols,
            "feature_biotype": raw_var.get("feature_biotype", pd.Series("", index=raw_var.index)).astype(str),
        }
    )
    obs = adata.obs.copy()
    obs.insert(0, "cell_id", obs.index.astype(str))
    sp.save_npz(OUT / "counts_raw.npz", counts)
    obs.to_csv(OUT / "obs.csv", index=False)
    var.to_csv(OUT / "var.csv", index=False)

    label = "BroadCellType"
    keep = obs[label].astype(str).isin(
        obs[label].value_counts()[lambda s: s >= CAP_PER_CLASS].index
    )
    selected = balanced_sample(obs.loc[keep].copy(), label, "donor_id")
    positions = adata.obs_names.get_indexer(selected)
    if (positions < 0).any() or len(set(positions)) != len(positions):
        raise ValueError("Liver selected-cell positions are not unique")
    np.save(OUT / "benchmark_row_positions.npy", positions.astype(np.int32))
    sp.save_npz(OUT / "benchmark_counts_raw.npz", counts[positions].tocsr())
    obs.loc[selected].to_csv(OUT / "benchmark_obs.csv")

    total_expression = np.asarray(counts.sum(axis=1)).ravel()
    detected = np.asarray((counts > 0).sum(axis=0)).ravel()
    gene_mass = np.asarray(counts.sum(axis=0)).ravel()
    symbols_upper = pd.Series(symbols).str.upper()
    ensembl = pd.Series(adata.raw.var_names.astype(str))
    gf30 = pickle.load(
        open(
            ROOT / "work/data/Geneformer_gc30M_token_dictionary.pkl",
            "rb",
        )
    )
    gf104 = pickle.load(
        open(
            ROOT / "work/data/Geneformer_gc104M_token_dictionary.pkl",
            "rb",
        )
    )
    scgpt_default = json.load(
        open(ROOT / "work/data/scGPT_default_gene_vocab.json", encoding="utf-8")
    )
    scgpt_census = json.load(
        open(ROOT / "work/data/scGPT_default_census_vocab.json", encoding="utf-8")
    )
    scfoundation = pd.read_csv(
        ROOT
        / "work/external/scFoundation/model/OS_scRNA_gene_index.19264.tsv",
        sep="\t",
    )["gene_name"].astype(str).str.upper()
    scbert = json.load(
        open(
            ROOT / "work/models/cape_scbert/vocab.json",
            encoding="utf-8",
        )
    )
    uce = torch.load(
        ROOT
        / "work/models/UCE_helical/uce/protein_embeddings/"
        "Homo_sapiens.GRCh38.gene_symbol_to_embedding_ESM2.pt",
        map_location="cpu",
        weights_only=True,
    )
    vocabularies = {
        "Geneformer_gc30M": (
            ensembl.isin({str(x) for x in gf30 if str(x).startswith("ENSG")}).to_numpy(),
            "Ensembl",
        ),
        "Geneformer_gc104M": (
            ensembl.isin({str(x) for x in gf104 if str(x).startswith("ENSG")}).to_numpy(),
            "Ensembl",
        ),
        "scGPT_whole_human": (
            symbols_upper.isin({str(x).upper() for x in scgpt_default}).to_numpy(),
            "symbol",
        ),
        "scGPT_census": (
            symbols_upper.isin({str(x).upper() for x in scgpt_census}).to_numpy(),
            "symbol",
        ),
        "scFoundation": (
            symbols_upper.isin(set(scfoundation)).to_numpy(),
            "symbol",
        ),
        "scBERT": (
            symbols_upper.isin({str(x).upper() for x in scbert}).to_numpy(),
            "symbol",
        ),
        "UCE4layer": (
            symbols_upper.isin({str(x).upper() for x in uce.keys()}).to_numpy(),
            "symbol",
        ),
    }
    rows = []
    for model, (visible, id_type) in vocabularies.items():
        visible_expr = np.asarray(counts[:, visible].sum(axis=1)).ravel()
        cell_fraction = np.divide(
            visible_expr,
            total_expression,
            out=np.full(len(total_expression), np.nan),
            where=total_expression > 0,
        )
        rows.append(
            {
                "dataset": "human_liver",
                "model": model,
                "identifier_type": id_type,
                "n_genes_full": int(counts.shape[1]),
                "n_detected_genes_full": int((detected > 0).sum()),
                "n_visible_genes": int(visible.sum()),
                "gene_level_visibility_percent": float(100 * visible.mean()),
                "expression_mass_pooled_percent": float(
                    100 * gene_mass[visible].sum() / gene_mass.sum()
                ),
                "cell_expression_mean_percent": float(100 * np.nanmean(cell_fraction)),
                "cell_expression_sd_percent": float(100 * np.nanstd(cell_fraction, ddof=1)),
                "cell_expression_median_percent": float(100 * np.nanmedian(cell_fraction)),
            }
        )
    pd.DataFrame(rows).to_csv(OUT / "liver_visibility_summary.csv", index=False)

    manifest = {
        "dataset": "MacParland et al. human liver CELLxGENE asset",
        "source_url": "https://datasets.cellxgene.cziscience.com/9681a962-f2d0-4d53-8127-7ac87f2bd799.h5ad",
        "source_path": str(SOURCE),
        "source_bytes": SOURCE.stat().st_size,
        "source_sha256": sha256(SOURCE),
        "n_cells": int(adata.n_obs),
        "n_genes": int(adata.n_vars),
        "raw_integer_counts": True,
        "label_column": label,
        "donor_column": "donor_id",
        "n_donors": int(obs["donor_id"].nunique()),
        "author_label_counts_full": obs[label].value_counts().to_dict(),
        "admissible_classes_ge100": sorted(obs.loc[keep, label].unique()),
        "benchmark_sampling": "round-robin donor-stratified; up to 100 cells per broad class",
        "benchmark_seed": SEED,
        "benchmark_cells": int(len(selected)),
        "benchmark_label_counts": {
            str(k): int(v)
            for k, v in obs.loc[selected, label].value_counts().items()
            if int(v) > 0
        },
        "benchmark_donor_counts": obs.loc[selected, "donor_id"].value_counts().to_dict(),
        "full_transcriptome_role": "third complete transcriptome tissue",
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
