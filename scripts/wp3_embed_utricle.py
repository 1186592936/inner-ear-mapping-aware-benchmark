import gc
import json
import pathlib
import pickle
import sys
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from transformers import BertForMaskedLM


ROOT = pathlib.Path(__file__).resolve().parents[2]
DATA = ROOT / "work" / "data"
WP3 = ROOT / "work" / "wp3"
GF_MODEL = ROOT / "work" / "models" / "Geneformer-V2-104M"
SC_MODEL = ROOT / "work" / "models" / "scGPT_whole_human"
sys.path.insert(0, str(ROOT / "work" / "external" / "scGPT-main"))


def load_subset():
    X = sp.load_npz(WP3 / "utricle_subset_counts.npz").tocsr()
    obs = pd.read_csv(WP3 / "utricle_subset_obs.csv", index_col=0)
    var = pd.read_csv(WP3 / "utricle_subset_var.csv", index_col=0)
    return X, obs, var


def resolve_var(var):
    var = var.copy()
    idx = var.index.astype(str)
    var["_index"] = idx
    if "ensembl_id" in var.columns:
        ens = var["ensembl_id"].astype(str)
    elif idx.str.startswith("ENSG").any():
        ens = pd.Series(idx, index=var.index)
    else:
        ens = pd.Series([""] * len(var), index=var.index)
    for c in ["gene_symbol", "gene_name", "feature_name", "symbol"]:
        if c in var.columns:
            sym = var[c].astype(str)
            break
    else:
        sym = pd.Series(idx, index=var.index)
    var["_ensembl"] = ens.values
    var["_symbol"] = sym.values
    return var


def geneformer_embeddings(
    X,
    var,
    obs,
    batch_size=8,
    max_genes=510,
    prefix="utricle",
    token_dictionary_path=None,
    median_dictionary_path=None,
    model_dir=None,
    output_dir=None,
):
    token_dictionary_path = pathlib.Path(
        token_dictionary_path
        or DATA / "Geneformer_gc104M_token_dictionary.pkl"
    )
    median_dictionary_path = pathlib.Path(
        median_dictionary_path
        or DATA / "Geneformer_gc104M_gene_median.pkl"
    )
    model_dir = pathlib.Path(model_dir or GF_MODEL)
    output_dir = pathlib.Path(output_dir or WP3)
    token_dict = pickle.load(open(token_dictionary_path, "rb"))
    med = pickle.load(open(median_dictionary_path, "rb"))
    ens = var["_ensembl"].astype(str).to_numpy()
    valid_idx = np.array(
        [i for i, e in enumerate(ens) if e in token_dict and e in med and med[e] > 0],
        dtype=np.int64,
    )
    valid_ens = ens[valid_idx]
    valid_med = np.array([med[e] for e in valid_ens], dtype=np.float64)
    Xv = X[:, valid_idx].tocsr()
    total_counts = np.asarray(X.sum(axis=1)).ravel().astype(float)
    has_special_tokens = "<cls>" in token_dict and "<eos>" in token_dict
    cls_id = int(token_dict["<cls>"]) if has_special_tokens else None
    eos_id = int(token_dict["<eos>"]) if has_special_tokens else None
    sequences = []
    seq_meta = []
    for i in range(Xv.shape[0]):
        row = Xv.getrow(i)
        nz = row.indices
        vals = row.data.astype(float)
        total = total_counts[i] if total_counts[i] > 0 else vals.sum()
        scaled = vals / total * 10000.0 / valid_med[nz]
        order = np.argsort(-scaled, kind="stable")[:max_genes]
        tokens = [int(token_dict[valid_ens[j]]) for j in nz[order]]
        sequences.append(
            ([cls_id] + tokens + [eos_id])
            if has_special_tokens
            else tokens
        )
        seq_meta.append(
            {
                "visible_gene_count": int(len(nz)),
                "visible_count_fraction": float(vals.sum() / total_counts[i])
                if total_counts[i] > 0
                else np.nan,
                "input_length": int(
                    len(tokens) + (2 if has_special_tokens else 0)
                ),
            }
        )
    pd.DataFrame(seq_meta, index=obs.index).to_csv(
        output_dir / f"{prefix}_geneformer_sequence_metadata.csv"
    )
    model = BertForMaskedLM.from_pretrained(
        model_dir, local_files_only=True
    ).eval()
    pad_id = int(token_dict["<pad>"])
    order = np.argsort([len(s) for s in sequences], kind="stable")
    inv = np.empty_like(order)
    inv[order] = np.arange(len(order))
    embs = []
    started = time.time()
    with torch.inference_mode():
        for b0 in range(0, len(order), batch_size):
            idx = order[b0 : b0 + batch_size]
            batch = [sequences[i] for i in idx]
            mlen = max(len(s) for s in batch)
            ids = torch.full((len(batch), mlen), pad_id, dtype=torch.long)
            att = torch.zeros((len(batch), mlen), dtype=torch.long)
            pmask = torch.zeros((len(batch), mlen), dtype=torch.float32)
            for j, seq in enumerate(batch):
                ids[j, : len(seq)] = torch.tensor(seq)
                att[j, : len(seq)] = 1
                if has_special_tokens and len(seq) > 2:
                    pmask[j, 1 : len(seq) - 1] = 1
                elif not has_special_tokens:
                    pmask[j, : len(seq)] = 1
            out = model(input_ids=ids, attention_mask=att, output_hidden_states=True)
            h = out.hidden_states[-1]
            pooled = (h * pmask.unsqueeze(-1)).sum(1) / pmask.sum(1, keepdim=True).clamp(min=1)
            embs.append(pooled.cpu().numpy().astype(np.float32))
            if b0 == 0 or (b0 // batch_size + 1) % 10 == 0:
                print("GF batch", b0 // batch_size + 1, "elapsed", round(time.time() - started, 1), flush=True)
    embs = np.vstack(embs)[inv]
    meta = {
        "n_cells": int(len(obs)),
        "shape": list(embs.shape),
        "finite": bool(np.isfinite(embs).all()),
        "elapsed_s": time.time() - started,
        "max_genes": max_genes,
        "model_dir": str(model_dir),
        "token_dictionary": str(token_dictionary_path),
        "median_dictionary": str(median_dictionary_path),
        "special_tokens_used": has_special_tokens,
    }
    del model
    gc.collect()
    return embs, meta


def scgpt_embeddings(
    X,
    var,
    obs,
    batch_size=16,
    max_length=1200,
    n_bins=51,
    prefix="utricle",
    model_dir=None,
    output_dir=None,
):
    import json
    from wp2_scgpt_embed import instantiate_model
    from scgpt.model import TransformerModel  # noqa

    model_dir = pathlib.Path(model_dir or SC_MODEL)
    output_dir = pathlib.Path(output_dir or WP3)
    vocab = json.load(open(model_dir / "vocab.json", encoding="utf-8"))
    args = json.load(open(model_dir / "args.json", encoding="utf-8"))
    symbols = var["_symbol"].astype(str).to_numpy()
    valid_idx = np.array([i for i, s in enumerate(symbols) if s in vocab], dtype=np.int64)
    valid_sym = symbols[valid_idx]
    Xv = X[:, valid_idx].tocsr()
    cls_id = int(vocab["<cls>"])
    rng = np.random.default_rng(0)
    np.random.seed(0)
    cells = []
    seq_meta = []
    for i in range(Xv.shape[0]):
        row = Xv.getrow(i)
        nz = row.indices
        raw = row.data.astype(float)
        total = raw.sum()
        norm = np.log1p(raw / total * 10000.0) if total > 0 else raw.copy()
        if len(nz):
            edges = np.quantile(norm, np.linspace(0, 1, n_bins - 1))
            left = np.digitize(norm, edges)
            right = np.digitize(norm, edges, right=True)
            digits = np.ceil(np.random.rand(len(norm)) * (right - left) + left).astype(np.int64)
            digits = np.clip(digits, 1, n_bins - 1)
        else:
            digits = norm.astype(np.int64)
        gene_ids = np.array([int(vocab[valid_sym[j]]) for j in nz], dtype=np.int64)
        if len(nonzero := gene_ids) > max_length - 1:
            chosen = rng.choice(len(gene_ids), size=max_length - 1, replace=False)
            gene_ids = gene_ids[chosen]
            digits = digits[chosen]
        ids = np.concatenate(([cls_id], gene_ids)).astype(np.int64)
        vals = np.concatenate(([-2.0], digits.astype(np.float32))).astype(np.float32)
        cells.append((ids, vals))
        seq_meta.append(
            {
                "visible_gene_count": int(len(nz)),
                "visible_count_fraction": float(total / np.asarray(X.getrow(i).sum()).ravel()[0])
                if X.getrow(i).nnz
                else np.nan,
                "input_length": int(len(ids)),
            }
        )
    pd.DataFrame(seq_meta, index=obs.index).to_csv(
        output_dir / f"{prefix}_scgpt_sequence_metadata.csv"
    )
    model = instantiate_model(vocab, args, model_dir=model_dir)
    pad_id = int(vocab[args["pad_token"]])
    pad_val = float(args["pad_value"])
    order = np.argsort([len(x[0]) for x in cells], kind="stable")
    inv = np.empty_like(order)
    inv[order] = np.arange(len(order))
    embs = []
    started = time.time()
    with torch.inference_mode():
        for b0 in range(0, len(order), batch_size):
            idx = order[b0 : b0 + batch_size]
            batch = [cells[i] for i in idx]
            mlen = max(len(x[0]) for x in batch)
            ids = torch.full((len(batch), mlen), pad_id, dtype=torch.long)
            vals = torch.full((len(batch), mlen), pad_val, dtype=torch.float32)
            for j, (g, v) in enumerate(batch):
                ids[j, : len(g)] = torch.tensor(g)
                vals[j, : len(v)] = torch.tensor(v)
            h = model._encode(ids, vals, src_key_padding_mask=ids.eq(pad_id))
            e = h[:, 0, :].cpu().numpy().astype(np.float32)
            e = e / np.linalg.norm(e, axis=1, keepdims=True)
            embs.append(e)
            if b0 == 0 or (b0 // batch_size + 1) % 10 == 0:
                print("scGPT batch", b0 // batch_size + 1, "elapsed", round(time.time() - started, 1), flush=True)
    embs = np.vstack(embs)[inv]
    meta = {
        "n_cells": int(len(obs)),
        "shape": list(embs.shape),
        "finite": bool(np.isfinite(embs).all()),
        "mean_norm": float(np.linalg.norm(embs, axis=1).mean()),
        "elapsed_s": time.time() - started,
        "max_length": max_length,
        "n_bins": n_bins,
        "model_dir": str(model_dir),
    }
    del model
    gc.collect()
    return embs, meta


def main():
    torch.set_num_threads(min(16, torch.get_num_threads()))
    X, obs, var = load_subset()
    var = resolve_var(var)
    print("subset", X.shape, X.nnz, "X range", X.data.min(), X.data.max(), flush=True)
    is_integer = bool(np.allclose(X.data, np.rint(X.data)))
    if not is_integer:
        print("X is log-normalized float; using expm1 back-transform to counts-like scale", flush=True)
        X.data = np.expm1(X.data).astype(np.float32)
    print("resolved ensembl", (var["_ensembl"].str.startswith("ENSG")).sum(), "symbols", var["_symbol"].nunique(), flush=True)
    gf, gf_meta = geneformer_embeddings(X, var, obs)
    np.save(WP3 / "utricle_geneformer_v2_104m_embeddings.npy", gf)
    gf_meta["x_was_integer"] = is_integer
    gf_meta["x_preprocess"] = "identity" if is_integer else "expm1 back-transform before model normalization"
    (WP3 / "utricle_geneformer_v2_104m_metadata.json").write_text(json.dumps(gf_meta, indent=2), encoding="utf-8")
    sc, sc_meta = scgpt_embeddings(X, var, obs)
    np.save(WP3 / "utricle_scgpt_whole_human_embeddings.npy", sc)
    sc_meta["x_was_integer"] = is_integer
    sc_meta["x_preprocess"] = "identity" if is_integer else "expm1 back-transform before model normalization"
    (WP3 / "utricle_scgpt_whole_human_metadata.json").write_text(json.dumps(sc_meta, indent=2), encoding="utf-8")
    print(json.dumps({"geneformer": gf_meta, "scgpt": sc_meta}, indent=2))


if __name__ == "__main__":
    main()
