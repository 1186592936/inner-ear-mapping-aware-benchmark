"""Matched miniature pretraining ablation for inner-ear expression transfer.

Three arms share architecture, tokenizer, parameter count, optimizer, and
supervised budget:
  random_init: no unlabeled pretraining;
  inner_ear_pretrained: masked expression modeling on developing mouse cochlea;
  shuffled_pretrained: identical training on a marginals-preserving shuffled corpus.
This is a mechanism-controlled miniature experiment, not a causal decomposition
of Geneformer or scGPT pretraining.
"""

from __future__ import annotations

import argparse
import copy
import json
import pathlib
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = pathlib.Path(__file__).resolve().parents[2]
PRE = ROOT / "work/gse137299/prepared"
HUMAN = ROOT / "work/wp3/gse207817_raw"
WP1 = ROOT / "work/wp1"
OUT = ROOT / "work/wp7/matched_pretraining"
OUT.mkdir(parents=True, exist_ok=True)

STAGES = ["E14", "E16", "P1", "P7"]
MAX_LEN = 128
VOCAB_SIZE = 2000
D = 64
HEADS = 4
LAYERS = 2


class ExpressionTransformer(nn.Module):
    def __init__(self, vocab=VOCAB_SIZE, d=D, heads=HEADS, layers=LAYERS):
        super().__init__()
        self.d = d
        self.pad_id = 0
        self.mask_id = vocab + 1
        self.gene = nn.Embedding(vocab + 2, d, padding_idx=0)
        self.value = nn.Sequential(nn.Linear(1, 16), nn.GELU(), nn.Linear(16, d))
        self.mask_value = nn.Parameter(torch.zeros(d))
        layer = nn.TransformerEncoderLayer(
            d_model=d,
            nhead=heads,
            dim_feedforward=2 * d,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=layers)
        self.norm = nn.LayerNorm(d)
        self.output = nn.Linear(d, 1)

    def forward(self, ids, values, return_hidden=False):
        padding = ids.eq(self.pad_id)
        x = self.gene(ids) + self.value(values.unsqueeze(-1))
        masked = ids.eq(self.mask_id)
        x = torch.where(masked.unsqueeze(-1), self.mask_value.expand_as(x), x)
        x = x.masked_fill(padding.unsqueeze(-1), 0)
        h = self.norm(self.encoder(x, src_key_padding_mask=padding))
        if return_hidden:
            return h, padding
        return self.output(h).squeeze(-1)


def normalize_dense(values):
    values = np.asarray(values, dtype=np.float32)
    totals = values.sum(axis=1, keepdims=True)
    values = np.divide(
        values, totals, out=np.zeros_like(values), where=totals > 0
    )
    return np.log1p(values * 10000.0).astype(np.float32)


def build_vocabulary():
    mapping = pd.read_csv(WP1 / "wp1_ncbi_mapping_by_gene.tsv", sep="\t", dtype=str)
    mapping = mapping[mapping["ncbi_state"].eq("single_human_ortholog")].copy()
    p1_var = pd.read_csv(PRE / "P1_var.csv")["gene"].astype(str)
    human_var = pd.read_csv(HUMAN / "var.csv")
    human_symbols = set(human_var["gene_symbol"].astype(str))
    symbol_to_mouse = {}
    for row in mapping.itertuples(index=False):
        human = str(row.human_symbols)
        if human in human_symbols:
            symbol_to_mouse.setdefault(human, str(row.mouse_symbol))
    mouse_to_index = {symbol: i for i, symbol in enumerate(p1_var)}
    candidates = sorted(
        human for human, mouse in symbol_to_mouse.items() if mouse in mouse_to_index
    )
    p1 = sp.load_npz(PRE / "P1_counts.npz").tocsr()[:, [mouse_to_index[symbol_to_mouse[x]] for x in candidates]]
    means = np.asarray(p1.mean(axis=0)).ravel()
    mean_sq = np.asarray(p1.power(2).mean(axis=0)).ravel()
    top = np.argsort(-(mean_sq - means**2))[:VOCAB_SIZE]
    vocab = [candidates[i] for i in top]
    return vocab, symbol_to_mouse


def stage_dense(stage, vocab, symbol_to_mouse):
    var = pd.read_csv(PRE / f"{stage}_var.csv")["gene"].astype(str).to_numpy()
    symbol_to_col = {}
    for i, symbol in enumerate(var):
        symbol_to_col.setdefault(symbol, i)
    cols = []
    positions = []
    for position, human in enumerate(vocab):
        mouse = symbol_to_mouse[human]
        if mouse in symbol_to_col:
            cols.append(symbol_to_col[mouse])
            positions.append(position)
    selected = sp.load_npz(PRE / f"{stage}_counts.npz").tocsr()[:, cols].toarray()
    selected = normalize_dense(selected)
    out = np.zeros((selected.shape[0], len(vocab)), dtype=np.float32)
    out[:, positions] = selected
    return out, vocab


def human_dense(vocab):
    var = pd.read_csv(HUMAN / "var.csv")
    symbol_to_col = {}
    for i, symbol in enumerate(var["gene_symbol"].astype(str)):
        symbol_to_col.setdefault(symbol, i)
    cols = [symbol_to_col[x] for x in vocab]
    x = sp.load_npz(HUMAN / "counts_raw.npz").tocsr()[:, cols].toarray()
    return normalize_dense(x)


def make_sequences(dense, length=MAX_LEN, seed=0):
    rng = np.random.default_rng(seed)
    ids = np.zeros((dense.shape[0], length), dtype=np.int64)
    vals = np.zeros((dense.shape[0], length), dtype=np.float32)
    for row in range(dense.shape[0]):
        nz = np.flatnonzero(dense[row] > 0)
        values = dense[row, nz]
        take = min(length, len(nz))
        if take == 0:
            continue
        if len(nz) > take:
            selected = np.argpartition(values, -take)[-take:]
        else:
            selected = np.arange(len(nz))
        selected = selected[np.argsort(-values[selected], kind="stable")]
        cols = nz[selected]
        ids[row, :take] = cols + 1
        vals[row, :take] = values[selected]
    return ids, vals


def shuffled_dense(real, seed):
    rng = np.random.default_rng(seed)
    out = np.empty_like(real)
    for j in range(real.shape[1]):
        out[:, j] = real[rng.permutation(real.shape[0]), j]
    return out


def pretrain(model, ids, vals, epochs, seed, batch_size=128, threads=20):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    model.train()
    losses = []
    started = time.time()
    for _ in range(epochs):
        order = rng.permutation(len(ids))
        epoch_loss = []
        for start in range(0, len(order), batch_size):
            idx = order[start : start + batch_size]
            xids = torch.from_numpy(ids[idx].copy())
            xvals = torch.from_numpy(vals[idx].copy())
            valid = xids.ne(0)
            mask = valid & (torch.rand(xids.shape) < 0.2)
            target = xvals[mask]
            xvals[mask] = 0
            xids[mask] = model.mask_id
            opt.zero_grad(set_to_none=True)
            pred = model(xids, xvals)
            loss = nn.functional.mse_loss(pred[mask], target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            epoch_loss.append(float(loss.detach()))
        losses.append(float(np.mean(epoch_loss)))
        print(
            json.dumps(
                {
                    "event": "pretrain_epoch",
                    "seed": seed,
                    "epoch": len(losses),
                    "loss": losses[-1],
                    "elapsed_s": time.time() - started,
                }
            ),
            flush=True,
        )
    return {"losses": losses, "elapsed_s": time.time() - started}


def embeddings(model, ids, vals, batch_size=256):
    model.eval()
    output = []
    with torch.inference_mode():
        for start in range(0, len(ids), batch_size):
            h, padding = model(
                torch.from_numpy(ids[start : start + batch_size]),
                torch.from_numpy(vals[start : start + batch_size]),
                return_hidden=True,
            )
            w = (~padding).float().unsqueeze(-1)
            output.append((h * w).sum(1).div(w.sum(1).clamp(min=1)).numpy())
    return np.vstack(output).astype(np.float32)


def frozen_eval(emb, obs):
    y = obs["cell_type"].astype(str).to_numpy()
    groups = obs["Sample"].astype(str).to_numpy()
    condition = obs["condition"].astype(str).to_numpy()
    rows = []
    for scheme in ["stratified5", "leave_one_sample", "cross_condition"]:
        pred = np.empty(len(y), dtype=object)
        if scheme == "stratified5":
            splits = [list(StratifiedKFold(5, shuffle=True, random_state=0).split(emb, y))]
            splits = splits[0]
        elif scheme == "leave_one_sample":
            splits = list(GroupKFold(8).split(emb, y, groups=groups))
        else:
            splits = [
                split
                for split in [
                    (
                        np.flatnonzero(condition == "od"),
                        np.flatnonzero(condition == "vs"),
                    ),
                    (
                        np.flatnonzero(condition == "vs"),
                        np.flatnonzero(condition == "od"),
                    ),
                ]
            ]
        for tr, te in splits:
            clf = make_pipeline(
                StandardScaler(),
                LogisticRegression(C=1.0, max_iter=5000, class_weight="balanced"),
            )
            clf.fit(emb[tr], y[tr])
            pred[te] = clf.predict(emb[te])
        rows.append(
            {
                "scheme": scheme,
                "accuracy": accuracy_score(y, pred),
                "balanced_accuracy": balanced_accuracy_score(y, pred),
                "macro_f1": f1_score(y, pred, average="macro"),
            }
        )
    return rows


def finetune(model, ids, vals, labels, train_idx, test_idx, seed, epochs=8, label_budget="all"):
    torch.manual_seed(seed)
    torch.set_num_threads(min(20, torch.get_num_threads()))
    classes = sorted(set(labels))
    class_map = {x: i for i, x in enumerate(classes)}
    y = np.array([class_map[x] for x in labels], dtype=np.int64)
    net = copy.deepcopy(model)
    head = nn.Linear(net.d, len(classes))
    opt = torch.optim.AdamW(
        list(net.parameters()) + list(head.parameters()), lr=1e-4, weight_decay=0.01
    )
    rng = np.random.default_rng(seed)
    if label_budget != "all":
        fraction = float(label_budget)
        selected = []
        for cls in range(len(classes)):
            ids_cls = train_idx[y[train_idx] == cls]
            size = max(5, int(np.ceil(len(ids_cls) * fraction)))
            selected.extend(rng.choice(ids_cls, min(size, len(ids_cls)), replace=False))
        train_idx = np.asarray(selected, dtype=int)
    counts = np.bincount(y[train_idx], minlength=len(classes))
    weights = torch.tensor((counts.sum() / (len(classes) * counts)), dtype=torch.float32)
    criterion = nn.CrossEntropyLoss(weight=weights)
    for _ in range(epochs):
        net.train()
        head.train()
        order = rng.permutation(train_idx)
        for start in range(0, len(order), 64):
            idx = order[start : start + 64]
            opt.zero_grad(set_to_none=True)
            h, padding = net(
                torch.from_numpy(ids[idx]),
                torch.from_numpy(vals[idx]),
                return_hidden=True,
            )
            w = (~padding).float().unsqueeze(-1)
            pooled = (h * w).sum(1).div(w.sum(1).clamp(min=1))
            logits = head(pooled)
            loss = criterion(logits, torch.from_numpy(y[idx]))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(net.parameters()) + list(head.parameters()), 1.0
            )
            opt.step()
    net.eval()
    head.eval()
    with torch.inference_mode():
        h, padding = net(
            torch.from_numpy(ids[test_idx]),
            torch.from_numpy(vals[test_idx]),
            return_hidden=True,
        )
        w = (~padding).float().unsqueeze(-1)
        pooled = (h * w).sum(1).div(w.sum(1).clamp(min=1))
        pred = head(pooled).argmax(1).numpy()
    truth = np.array([classes[x] for x in y[test_idx]])
    predicted = np.array([classes[x] for x in pred])
    return {
        "accuracy": accuracy_score(truth, predicted),
        "balanced_accuracy": balanced_accuracy_score(truth, predicted),
        "macro_f1": f1_score(truth, predicted, average="macro"),
        "n_train": len(train_idx),
    }


def split_indices(y, seed):
    from sklearn.model_selection import StratifiedShuffleSplit

    splitter = StratifiedShuffleSplit(1, test_size=0.3, random_state=seed)
    return next(splitter.split(np.zeros(len(y)), y))


def label_permutation_control(emb, labels, n_permutations, seed=20261227):
    """Observed and globally label-permuted five-fold balanced accuracy."""
    rng = np.random.default_rng(seed)
    folds = list(StratifiedKFold(5, shuffle=True, random_state=0).split(emb, labels))

    def score(labels_now):
        pred = np.empty(len(labels_now), dtype=object)
        for tr, te in StratifiedKFold(
            5, shuffle=True, random_state=0
        ).split(emb, labels_now):
            clf = make_pipeline(
                StandardScaler(),
                LogisticRegression(C=1.0, max_iter=5000, class_weight="balanced"),
            )
            clf.fit(emb[tr], labels_now[tr])
            pred[te] = clf.predict(emb[te])
        return balanced_accuracy_score(labels_now, pred)

    observed = score(labels)
    null = []
    for _ in range(n_permutations):
        null.append(score(rng.permutation(labels)))
    null = np.asarray(null)
    return {
        "observed_balanced_accuracy": observed,
        "null_mean": float(null.mean()),
        "null_sd": float(null.std(ddof=1)),
        "null_lo95": float(np.quantile(null, 0.025)),
        "null_hi95": float(np.quantile(null, 0.975)),
        "p_ge_observed": float((1 + np.sum(null >= observed)) / (len(null) + 1)),
        "n_permutations": n_permutations,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--pretrain-seeds", default="11,12,13")
    parser.add_argument("--finetune-seeds", default="500,501,502")
    parser.add_argument("--architectures", default="64,128")
    parser.add_argument("--finetune-epochs", type=int, default=8)
    parser.add_argument("--label-budgets", default="all,0.25")
    parser.add_argument("--n-label-permutations", type=int, default=100)
    parser.add_argument("--tag", default="enhanced")
    args = parser.parse_args()
    torch.set_num_threads(min(20, torch.get_num_threads()))
    out = OUT / args.tag
    out.mkdir(parents=True, exist_ok=True)
    vocab, symbol_to_mouse = build_vocabulary()
    parts = []
    names = []
    for stage in STAGES:
        dense, selected = stage_dense(stage, vocab, symbol_to_mouse)
        parts.append(dense)
        names.extend([stage] * len(dense))
    real_dense = np.vstack(parts)
    ids_real, vals_real = make_sequences(real_dense, seed=0)
    ids_shuffled, vals_shuffled = make_sequences(
        shuffled_dense(real_dense, seed=9001), seed=0
    )
    human = human_dense(vocab)
    hids, hvals = make_sequences(human, seed=0)
    human_obs = pd.read_csv(HUMAN / "obs.csv", index_col=0)
    human_y = human_obs["cell_type"].astype(str).to_numpy()
    pretrain_seeds = [int(x) for x in args.pretrain_seeds.split(",")]
    ft_seeds = [int(x) for x in args.finetune_seeds.split(",")]
    architectures = [int(x) for x in args.architectures.split(",")]
    label_budgets = args.label_budgets.split(",")
    rows, perm_rows, metadata = [], [], {
        "scope": "matched miniature transformer ablation; not a causal decomposition of Geneformer/scGPT",
        "architectures": [],
        "pretraining_cells": int(len(ids_real)),
        "pretraining_epochs": args.epochs,
        "pretrain_seeds": pretrain_seeds,
        "finetune_seeds": ft_seeds,
        "finetune_epochs": args.finetune_epochs,
        "label_budgets": label_budgets,
        "label_permutations": args.n_label_permutations,
        "token_selection": "top 2000 P1 mouse variance genes mapped one-to-one to human symbols and present in GSE207817",
    }
    for d_model in architectures:
        heads = 4 if d_model == 64 else 8
        arch_meta = {
            "d_model": d_model,
            "heads": heads,
            "layers": LAYERS,
            "vocab": len(vocab),
            "max_len": MAX_LEN,
        }
        metadata["architectures"].append(arch_meta)
        models = []
        for seed in pretrain_seeds:
            torch.manual_seed(seed)
            random_model = ExpressionTransformer(
                vocab=VOCAB_SIZE, d=d_model, heads=heads, layers=LAYERS
            )
            arch_meta["parameters"] = int(sum(p.numel() for p in random_model.parameters()))
            models.append(("random_init", seed, copy.deepcopy(random_model)))
            real_model = copy.deepcopy(random_model)
            stats = pretrain(real_model, ids_real, vals_real, args.epochs, seed)
            torch.save(real_model.state_dict(), out / f"d{d_model}_pretrained_real_seed{seed}.pt")
            models.append(("inner_ear_pretrained", seed, real_model))
            shuffled_model = copy.deepcopy(random_model)
            stats_s = pretrain(shuffled_model, ids_shuffled, vals_shuffled, args.epochs, seed)
            torch.save(shuffled_model.state_dict(), out / f"d{d_model}_pretrained_shuffled_seed{seed}.pt")
            models.append(("shuffled_pretrained", seed, shuffled_model))
            metadata.setdefault("pretrain_history", {}).setdefault(str(d_model), {})[str(seed)] = {
                "real": stats,
                "shuffled": stats_s,
            }
        for arm, base_seed, model in models:
            emb = embeddings(model, hids, hvals)
            np.save(out / f"d{d_model}_{arm}_seed{base_seed}_human_embeddings.npy", emb)
            for row in frozen_eval(emb, human_obs):
                rows.append({
                    "architecture": f"d{d_model}",
                    "arm": arm,
                    "base_seed": base_seed,
                    "regime": "frozen",
                    "label_budget": "none",
                    "train_test": row.pop("scheme"),
                    **row,
                })
            perm = label_permutation_control(
                emb, human_y, args.n_label_permutations
            )
            perm_rows.append(
                {
                    "architecture": f"d{d_model}",
                    "arm": arm,
                    "base_seed": base_seed,
                    **perm,
                }
            )
            for ft_seed in ft_seeds:
                tr, te = split_indices(human_y, ft_seed)
                for budget in label_budgets:
                    row = finetune(
                        model,
                        hids,
                        hvals,
                        human_y,
                        tr,
                        te,
                        ft_seed,
                        epochs=args.finetune_epochs,
                        label_budget=budget,
                    )
                    rows.append({
                        "architecture": f"d{d_model}",
                        "arm": arm,
                        "base_seed": base_seed,
                        "regime": "finetuned",
                        "label_budget": budget,
                        "train_test": f"split{ft_seed}",
                        **row,
                    })
    result = pd.DataFrame(rows)
    result.to_csv(out / "matched_pretraining_ablation_metrics.csv", index=False)
    pd.DataFrame(perm_rows).to_csv(out / "label_permutation_controls.csv", index=False)
    summary = (
        result.groupby(["architecture", "arm", "regime", "label_budget", "train_test"])[
            ["accuracy", "balanced_accuracy", "macro_f1"]
        ].agg(["mean", "std", "min", "max"]).reset_index()
    )
    summary.columns = ["_".join(x for x in c if x) for c in summary.columns]
    summary.to_csv(out / "matched_pretraining_ablation_summary.csv", index=False)
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (out / "vocabulary.json").write_text(json.dumps(vocab), encoding="utf-8")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
