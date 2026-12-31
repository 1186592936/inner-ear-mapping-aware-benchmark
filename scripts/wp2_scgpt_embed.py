import argparse
import json
import pathlib
import sys
import time

import numpy as np
import pandas as pd
import torch


ROOT = pathlib.Path(__file__).resolve().parents[2]
DATA = ROOT / "work" / "data"
WP1 = ROOT / "work" / "wp1"
WP2 = ROOT / "work" / "wp2"
MODEL = ROOT / "work" / "models" / "scGPT_whole_human"
SCGPT_SRC = ROOT / "work" / "external" / "scGPT-main"
WP2.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(SCGPT_SRC))

from scgpt.model import TransformerModel  # noqa: E402
from scgpt.utils import load_pretrained  # noqa: E402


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


def load_mapping_and_vocab(source="gorth", model_dir=None):
    model_dir = pathlib.Path(model_dir or MODEL)
    vocab = json.load(open(model_dir / "vocab.json", encoding="utf-8"))
    mouse_to_human = {}
    if source == "ncbi":
        ncbi = pd.read_csv(WP1 / "wp1_ncbi_mapping_by_gene.tsv", sep="\t")
        for _, row in ncbi.loc[
            ncbi["ncbi_state"] == "single_human_ortholog"
        ].iterrows():
            symbol = str(row["human_symbols"])
            if symbol in vocab:
                mouse_to_human[str(row["mouse_symbol"])] = symbol
    else:
        raw = pd.read_csv(
            WP1 / "gorth_raw.tsv", sep="\t", keep_default_na=False, dtype=str
        )
        raw = raw.replace({"N/A": "", "nan": "", "": ""})
        for mouse_symbol, group in raw.groupby("mouse_query"):
            valid = group.loc[
                group["human_ensembl"].str.startswith("ENSG")
                & group["human_symbol"].ne("")
            ]
            ids = sorted(set(valid["human_ensembl"]))
            syms = sorted(set(valid["human_symbol"]))
            if len(ids) == 1 and len(syms) == 1 and syms[0] in vocab:
                mouse_to_human[mouse_symbol] = syms[0]
    return vocab, mouse_to_human


def digitize_both(x, bins):
    left = np.digitize(x, bins)
    right = np.digitize(x, bins, right=True)
    rands = np.random.rand(len(x))
    digits = rands * (right - left) + left
    return np.ceil(digits).astype(np.int64)


def build_cells(counts, pheno, vocab, mouse_to_human, max_length=1200, n_bins=51):
    mapping = pd.Series(mouse_to_human).reindex(counts.index)
    mask = mapping.notna()
    valid = counts.loc[mask].copy()
    valid.index = mapping.loc[mask].values
    valid = valid.groupby(level=0).sum()
    valid = valid.loc[[x for x in valid.index if x in vocab]]

    cls_id = int(vocab["<cls>"])
    pad_value = -2
    rng = np.random.default_rng(0)
    np.random.seed(0)
    cells = []
    metadata = []
    for cell in pheno["cell"].astype(str):
        raw = valid[cell].to_numpy(dtype=np.float64)
        nonzero = np.flatnonzero(raw > 0)
        total = float(raw[nonzero].sum())
        norm = raw.copy()
        norm[nonzero] = np.log1p(raw[nonzero] / total * 10_000.0)
        nonzero_values = norm[nonzero]
        bin_edges = np.quantile(
            nonzero_values, np.linspace(0, 1, n_bins - 1)
        )
        digits = digitize_both(nonzero_values, bin_edges)
        digits = np.clip(digits, 1, n_bins - 1)
        gene_symbols = valid.index.to_numpy()[nonzero]
        gene_ids = np.array([vocab[x] for x in gene_symbols], dtype=np.int64)
        # Match the official scGPT embedding path: random sample without replacement
        # when the cell has more nonzero genes than max_length - 1.
        if len(nonzero) > max_length - 1:
            chosen = rng.choice(len(nonzero), size=max_length - 1, replace=False)
            gene_ids = gene_ids[chosen]
            digits = digits[chosen]
        ids = np.concatenate(([cls_id], gene_ids))
        vals = np.concatenate(([pad_value], digits)).astype(np.float32)
        cells.append((ids.astype(np.int64), vals))
        metadata.append(
            {
                "cell": cell,
                "mapped_nonzero_genes_in_vocab": int(len(nonzero)),
                "input_length": int(len(ids)),
                "mapped_count_fraction": float(
                    total / counts[cell].sum() if counts[cell].sum() > 0 else np.nan
                ),
            }
        )
    return cells, pd.DataFrame(metadata)


def instantiate_model(vocab, args, model_dir=None):
    model_dir = pathlib.Path(model_dir or MODEL)
    model = TransformerModel(
        ntoken=len(vocab),
        d_model=args["embsize"],
        nhead=args["nheads"],
        d_hid=args["d_hid"],
        nlayers=args["nlayers"],
        nlayers_cls=args["n_layers_cls"],
        n_cls=1,
        vocab=vocab,
        dropout=args["dropout"],
        pad_token=args["pad_token"],
        pad_value=args["pad_value"],
        do_mvc=args.get("MVC", True),
        do_dab=False,
        use_batch_labels=False,
        domain_spec_batchnorm=False,
        input_emb_style=args["input_emb_style"],
        n_input_bins=args["n_bins"],
        cell_emb_style="cls",
        mvc_decoder_style="inner product",
        ecs_threshold=0.3,
        explicit_zero_prob=False,
        use_fast_transformer=False,
        fast_transformer_backend="flash",
        pre_norm=False,
    )
    state = torch.load(
        model_dir / "best_model.pt", map_location="cpu", weights_only=False
    )
    model = load_pretrained(model, state, verbose=False)
    model.eval()
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=1200)
    parser.add_argument("--mapping-source", choices=["gorth", "ncbi"], default="gorth")
    parser.add_argument("--tag", default="")
    parser.add_argument("--model-dir", default=str(MODEL))
    parser.add_argument("--model-name", default="scgpt_whole_human")
    parser.add_argument("--threads", type=int, default=0)
    args_cli = parser.parse_args()
    torch.set_num_threads(
        args_cli.threads
        if args_cli.threads > 0
        else max(1, min(16, torch.get_num_threads()))
    )
    print("torch threads:", torch.get_num_threads(), "intraop:", torch.get_num_interop_threads())

    counts, pheno = load_inputs()
    if args_cli.limit:
        pheno = pheno.head(args_cli.limit).copy()
        counts = counts[pheno["cell"].astype(str).tolist()]
    vocab, mouse_to_human = load_mapping_and_vocab(
        args_cli.mapping_source, model_dir=args_cli.model_dir
    )
    cells, meta = build_cells(
        counts,
        pheno,
        vocab,
        mouse_to_human,
        max_length=args_cli.max_length,
        n_bins=51,
    )
    print(meta.describe(include="all").to_string())
    model_args = json.load(
        open(
            pathlib.Path(args_cli.model_dir) / "args.json",
            encoding="utf-8",
        )
    )
    # The key exists only for compatibility with an older constructor call.
    model = instantiate_model(vocab, model_args, model_dir=args_cli.model_dir)
    pad_token_id = int(vocab[model_args["pad_token"]])
    pad_value = float(model_args["pad_value"])
    order = np.argsort([len(x[0]) for x in cells], kind="stable")
    inv_order = np.empty_like(order)
    inv_order[order] = np.arange(len(order))
    embeddings = []
    started = time.time()
    with torch.inference_mode():
        for b0 in range(0, len(order), args_cli.batch_size):
            idx = order[b0 : b0 + args_cli.batch_size]
            batch = [cells[i] for i in idx]
            max_len = max(len(x[0]) for x in batch)
            input_ids = torch.full(
                (len(batch), max_len), pad_token_id, dtype=torch.long
            )
            expressions = torch.full(
                (len(batch), max_len), pad_value, dtype=torch.float32
            )
            for i, (ids, vals) in enumerate(batch):
                input_ids[i, : len(ids)] = torch.tensor(ids, dtype=torch.long)
                expressions[i, : len(vals)] = torch.tensor(vals, dtype=torch.float32)
            padding_mask = input_ids.eq(pad_token_id)
            hidden = model._encode(
                input_ids,
                expressions,
                src_key_padding_mask=padding_mask,
                batch_labels=None,
            )
            emb = hidden[:, 0, :].cpu().numpy().astype(np.float32)
            emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)
            embeddings.append(emb)
            if b0 == 0 or (b0 // args_cli.batch_size + 1) % 5 == 0:
                print(
                    f"batch {b0//args_cli.batch_size+1}/{(len(order)+args_cli.batch_size-1)//args_cli.batch_size} "
                    f"elapsed={time.time()-started:.1f}s max_len={max_len}",
                    flush=True,
                )
    embeddings = np.vstack(embeddings)[inv_order]
    suffix = f"_{args_cli.tag}" if args_cli.tag else ""
    np.save(WP2 / f"{args_cli.model_name}_embeddings{suffix}.npy", embeddings)
    meta.to_csv(
        WP2 / f"{args_cli.model_name}_sequence_metadata{suffix}.csv",
        index=False,
    )
    run_meta = {
        "model_dir": str(pathlib.Path(args_cli.model_dir).resolve()),
        "mapping_source": args_cli.mapping_source,
        "model_class": "scgpt.model.TransformerModel",
        "n_cells": int(len(meta)),
        "embedding_shape": list(embeddings.shape),
        "pooling": "CLS position of transformer output, then L2 normalized as in scgpt.tasks.cell_emb",
        "max_length": args_cli.max_length,
        "n_bins": 51,
        "normalization": "mapped counts normalized to 10,000 per cell, log1p, per-cell 51-bin quantile binning; CLS prepended with expression pad_value -2",
        "sampling": "uniform without replacement when nonzero genes exceed max_length - 1; NumPy RNG seed 0",
        "torch_version": torch.__version__,
        "torch_threads": torch.get_num_threads(),
        "elapsed_seconds": time.time() - started,
        "embedding_finite": bool(np.isfinite(embeddings).all()),
        "embedding_global_std": float(np.std(embeddings)),
        "embedding_mean_norm": float(np.linalg.norm(embeddings, axis=1).mean()),
    }
    (WP2 / f"{args_cli.model_name}_run_metadata{suffix}.json").write_text(
        json.dumps(run_meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(run_meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
