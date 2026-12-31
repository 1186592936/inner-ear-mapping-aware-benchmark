import argparse
import json
import pathlib
import pickle
import time

import numpy as np
import pandas as pd
import torch
from transformers import BertForMaskedLM


ROOT = pathlib.Path(__file__).resolve().parents[2]
DATA = ROOT / "work" / "data"
WP1 = ROOT / "work" / "wp1"
WP2 = ROOT / "work" / "wp2"
MODEL = ROOT / "work" / "models" / "Geneformer-V2-104M"
WP2.mkdir(parents=True, exist_ok=True)


def load_inputs():
    counts = pd.read_csv(
        DATA / "GSE71982_RSEM_Counts_Matrix.txt.gz",
        sep="\t",
        index_col=0,
        low_memory=False,
    )
    counts.index = counts.index.astype(str).str.replace('"', "", regex=False)
    counts = counts.drop(index=[x for x in ["EGFP", "tdTom"] if x in counts.index])
    counts = counts.apply(pd.to_numeric, errors="coerce").fillna(0.0)
    phenos = []
    for path in sorted(DATA.glob("GSE71982_*PhenoData.txt.gz")):
        frame = pd.read_csv(path, sep="\t")
        name_col = "Short_Name" if "Short_Name" in frame.columns else "ShortSampleName"
        part = frame[[name_col, "GroupID"]].rename(columns={name_col: "cell"})
        phenos.append(part)
    pheno = pd.concat(phenos, ignore_index=True).drop_duplicates("cell")
    cells = [c for c in pheno["cell"] if c in counts.columns]
    pheno = pheno.set_index("cell").loc[cells].reset_index()
    return counts[cells], pheno


def load_mapping_and_vocab(
    source="gorth",
    token_dictionary_path=None,
    median_dictionary_path=None,
):
    token_dictionary_path = pathlib.Path(
        token_dictionary_path
        or DATA / "Geneformer_gc104M_token_dictionary.pkl"
    )
    median_dictionary_path = pathlib.Path(
        median_dictionary_path
        or DATA / "Geneformer_gc104M_gene_median.pkl"
    )
    with open(token_dictionary_path, "rb") as handle:
        token_dict = pickle.load(handle)
    with open(median_dictionary_path, "rb") as handle:
        gene_median = pickle.load(handle)
    vocab = {k for k in token_dict if k.startswith("ENSG")}
    mouse_to_human = {}
    if source == "ncbi":
        ncbi = pd.read_csv(WP1 / "wp1_ncbi_mapping_by_gene.tsv", sep="\t")
        for _, row in ncbi.loc[
            ncbi["ncbi_state"] == "single_human_ortholog"
        ].iterrows():
            human_id = str(row["human_ensembles"])
            if human_id in vocab and human_id in gene_median:
                mouse_to_human[str(row["mouse_symbol"])] = human_id
    else:
        raw = pd.read_csv(
            WP1 / "gorth_raw.tsv", sep="\t", keep_default_na=False, dtype=str
        )
        raw = raw.replace({"N/A": "", "nan": "", "": ""})
        grouped = raw.groupby("mouse_query").agg(
            human_ids=(
                "human_ensembl",
                lambda x: sorted({v for v in x if str(v).startswith("ENSG")}),
            )
        )
        for mouse_symbol, row in grouped.iterrows():
            ids = row["human_ids"]
            if len(ids) == 1 and ids[0] in vocab and ids[0] in gene_median:
                mouse_to_human[mouse_symbol] = ids[0]
    return token_dict, gene_median, mouse_to_human


def build_sequences(counts, pheno, token_dict, gene_median, mouse_to_human, max_genes):
    human_ids = pd.Index(pd.Series(mouse_to_human).reindex(counts.index).dropna().values)
    mouse_to_human_series = pd.Series(mouse_to_human).reindex(counts.index)
    valid_mask = mouse_to_human_series.notna()
    counts_valid = counts.loc[valid_mask].copy()
    counts_valid.index = mouse_to_human_series.loc[valid_mask].values
    # Match Geneformer collapse-gene-IDs behavior: sum counts mapped to the same human Ensembl ID.
    counts_valid = counts_valid.groupby(level=0).sum()

    total_counts = counts.sum(axis=0).astype(float)
    medians = pd.Series(gene_median).reindex(counts_valid.index).astype(float)
    valid_median = medians.notna() & (medians > 0)
    counts_valid = counts_valid.loc[valid_median]
    medians = medians.loc[valid_median]

    sequences = []
    metadata_rows = []
    has_special_tokens = "<cls>" in token_dict and "<eos>" in token_dict
    cls = int(token_dict["<cls>"]) if has_special_tokens else None
    eos = int(token_dict["<eos>"]) if has_special_tokens else None
    for cell in pheno["cell"].astype(str):
        values = counts_valid[cell].to_numpy(dtype=np.float64)
        totals = float(total_counts.loc[cell])
        nonzero = np.flatnonzero(values > 0)
        scaled = values[nonzero] / totals * 10_000.0 / medians.to_numpy()[nonzero]
        order = np.argsort(-scaled, kind="stable")[:max_genes]
        selected_ids = counts_valid.index.to_numpy()[nonzero][order]
        selected_scaled = scaled[order]
        tokens = [int(token_dict[x]) for x in selected_ids]
        sequences.append(
            ([cls] + tokens + [eos]) if has_special_tokens else tokens
        )
        metadata_rows.append(
            {
                "cell": cell,
                "total_counts_all_mouse_genes": totals,
                "mapped_genes_in_vocab": int(len(nonzero)),
                "sequence_gene_tokens": int(len(tokens)),
                "sequence_length": int(
                    len(tokens) + (2 if has_special_tokens else 0)
                ),
                "mapped_vocab_count_fraction": float(
                    counts_valid[cell].sum() / totals if totals > 0 else np.nan
                ),
                "top_gene_median_scaled_sum": float(selected_scaled.sum()),
            }
        )
    meta = pd.DataFrame(metadata_rows)
    return sequences, meta


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--max-genes", type=int, default=510)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--mapping-source", choices=["gorth", "ncbi"], default="gorth")
    parser.add_argument("--tag", default="")
    parser.add_argument("--model-dir", default=str(MODEL))
    parser.add_argument(
        "--token-dict",
        default=str(DATA / "Geneformer_gc104M_token_dictionary.pkl"),
    )
    parser.add_argument(
        "--median-dict",
        default=str(DATA / "Geneformer_gc104M_gene_median.pkl"),
    )
    parser.add_argument("--model-name", default="geneformer_v2_104m")
    parser.add_argument("--threads", type=int, default=0)
    args = parser.parse_args()

    torch.set_num_threads(
        args.threads
        if args.threads > 0
        else max(1, min(16, torch.get_num_threads()))
    )
    print("torch threads:", torch.get_num_threads(), "intraop:", torch.get_num_interop_threads())
    counts, pheno = load_inputs()
    if args.limit:
        pheno = pheno.head(args.limit).copy()
        counts = counts[pheno["cell"].astype(str).tolist()]
    token_dict, gene_median, mouse_to_human = load_mapping_and_vocab(
        args.mapping_source,
        token_dictionary_path=args.token_dict,
        median_dictionary_path=args.median_dict,
    )
    sequences, seq_meta = build_sequences(
        counts, pheno, token_dict, gene_median, mouse_to_human, args.max_genes
    )
    print(seq_meta.describe(include="all").to_string())

    model = BertForMaskedLM.from_pretrained(
        args.model_dir, local_files_only=True
    )
    model.eval()
    pad_id = int(token_dict["<pad>"])
    has_special_tokens = "<cls>" in token_dict and "<eos>" in token_dict
    # Sort by length for efficient padding, then restore input order.
    order = np.argsort([len(x) for x in sequences], kind="stable")
    inv_order = np.empty_like(order)
    inv_order[order] = np.arange(len(order))
    embeddings = []
    started = time.time()
    with torch.inference_mode():
        for b0 in range(0, len(order), args.batch_size):
            idx = order[b0 : b0 + args.batch_size]
            batch = [sequences[i] for i in idx]
            max_len = max(len(x) for x in batch)
            input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
            attention = torch.zeros((len(batch), max_len), dtype=torch.long)
            pool_mask = torch.zeros((len(batch), max_len), dtype=torch.float32)
            for i, seq in enumerate(batch):
                input_ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
                attention[i, : len(seq)] = 1
                # V2 uses explicit CLS/EOS; V1 uses only ranked gene tokens.
                if has_special_tokens and len(seq) > 2:
                    pool_mask[i, 1 : len(seq) - 1] = 1.0
                elif not has_special_tokens:
                    pool_mask[i, : len(seq)] = 1.0
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention,
                output_hidden_states=True,
            )
            hidden = outputs.hidden_states[-1]
            pooled = (hidden * pool_mask.unsqueeze(-1)).sum(dim=1) / pool_mask.sum(
                dim=1, keepdim=True
            ).clamp(min=1.0)
            embeddings.append(pooled.cpu().numpy().astype(np.float32))
            if b0 == 0 or (b0 // args.batch_size + 1) % 5 == 0:
                print(
                    f"batch {b0 // args.batch_size + 1}/{(len(order)+args.batch_size-1)//args.batch_size} "
                    f"elapsed={time.time()-started:.1f}s max_len={max_len}",
                    flush=True,
                )
    embeddings = np.vstack(embeddings)
    embeddings = embeddings[inv_order]
    suffix = f"_{args.tag}" if args.tag else ""
    np.save(WP2 / f"{args.model_name}_embeddings{suffix}.npy", embeddings)
    seq_meta.to_csv(
        WP2 / f"{args.model_name}_sequence_metadata{suffix}.csv",
        index=False,
    )
    run_meta = {
        "model_dir": str(pathlib.Path(args.model_dir).resolve()),
        "token_dictionary": str(pathlib.Path(args.token_dict).resolve()),
        "median_dictionary": str(pathlib.Path(args.median_dict).resolve()),
        "mapping_source": args.mapping_source,
        "model_class": "BertForMaskedLM",
        "n_cells": int(len(seq_meta)),
        "embedding_shape": list(embeddings.shape),
        "pooling": "mean of last hidden state over gene tokens, excluding CLS/EOS and padding",
        "max_gene_tokens": args.max_genes,
        "normalization": "RSEM counts / total RSEM counts * 10000 / Geneformer gc104M gene median; descending rank-value encoding",
        "special_tokens": {
            "cls": int(token_dict["<cls>"]) if has_special_tokens else None,
            "eos": int(token_dict["<eos>"]) if has_special_tokens else None,
        },
        "torch_version": torch.__version__,
        "torch_threads": torch.get_num_threads(),
        "elapsed_seconds": time.time() - started,
        "embedding_finite": bool(np.isfinite(embeddings).all()),
        "embedding_global_std": float(np.std(embeddings)),
        "embedding_mean_norm": float(np.linalg.norm(embeddings, axis=1).mean()),
    }
    (WP2 / f"{args.model_name}_run_metadata{suffix}.json").write_text(
        json.dumps(run_meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(run_meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
