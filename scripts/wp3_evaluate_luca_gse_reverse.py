"""Reverse cross-laboratory transfer: Luca adult utricle to GSE207817."""

from __future__ import annotations

import json
import pathlib

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = pathlib.Path(__file__).resolve().parents[2]
WP3 = ROOT / "work/wp3"
LUCA = WP3 / "luca_external"
OUT = ROOT / "work/wp6/crosslab_bidirectional"
OUT.mkdir(parents=True, exist_ok=True)


def metrics(y, pred):
    recall = recall_score(
        y, pred, labels=["Hair", "Supporting"], average=None
    )
    return {
        "n": len(y),
        "accuracy": accuracy_score(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "macro_f1": f1_score(y, pred, average="macro"),
        "hair_recall": recall[0],
        "supporting_recall": recall[1],
    }


def normalized_luca():
    x = sp.load_npz(LUCA / "counts_countlike.npz").tocsr().astype(np.float64)
    totals = np.asarray(x.sum(axis=1)).ravel()
    inv = np.divide(10000.0, totals, out=np.zeros_like(totals), where=totals > 0)
    x = sp.diags(inv) @ x
    x.data = np.log1p(x.data)
    return x


def reverse_hvg_features():
    source_x = sp.load_npz(WP3 / "utricle_subset_counts.npz").tocsr()
    source_obs = pd.read_csv(WP3 / "utricle_subset_obs.csv", index_col=0)
    source_var = pd.read_csv(WP3 / "utricle_subset_var.csv", index_col=0)
    use = source_obs["cell_type"].astype(str).ne("Hair cell precursors").to_numpy()
    target_x = normalized_luca()
    target_var = pd.read_csv(LUCA / "var.csv", index_col=0)
    source_symbols = source_var["gene_symbol"].astype(str).to_numpy()
    target_symbols = target_var["gene_symbol"].astype(str).to_numpy()
    source_map, target_map = {}, {}
    for i, symbol in enumerate(source_symbols):
        source_map.setdefault(symbol, i)
    for i, symbol in enumerate(target_symbols):
        target_map.setdefault(symbol, i)
    genes = sorted(set(source_map) & set(target_map))
    xt = target_x[:, [target_map[g] for g in genes]]
    means = np.asarray(xt.mean(axis=0)).ravel()
    mean_squares = np.asarray(xt.power(2).mean(axis=0)).ravel()
    top = np.argsort(-(mean_squares - means**2))[:2000]
    selected = [genes[i] for i in top]
    train = target_x[:, [target_map[g] for g in selected]].toarray()
    test = source_x[use][:, [source_map[g] for g in selected]].toarray()
    return train, test


def main():
    luca_obs = pd.read_csv(LUCA / "obs.csv", index_col=0)
    train_y = luca_obs["coarse_label"].astype(str).to_numpy()
    source_obs = pd.read_csv(WP3 / "utricle_subset_obs.csv", index_col=0)
    use = source_obs["cell_type"].astype(str).ne("Hair cell precursors").to_numpy()
    y = np.where(
        source_obs.loc[use, "cell_type"].astype(str).str.contains("HC"),
        "Hair",
        "Supporting",
    )
    rows, predictions = [], []
    xt, xe = reverse_hvg_features()
    models = [
        (
            "HVG2000_logistic_reverse",
            xt,
            xe,
            make_pipeline(
                StandardScaler(),
                LogisticRegression(C=1.0, max_iter=5000, class_weight="balanced"),
            ),
        )
    ]
    for name in ["geneformer", "scgpt"]:
        train = np.load(LUCA / f"{name}_embeddings.npy")
        source_file = (
            WP3 / "utricle_geneformer_v2_104m_embeddings.npy"
            if name == "geneformer"
            else WP3 / "utricle_scgpt_whole_human_embeddings.npy"
        )
        test = np.load(source_file)[use]
        models.append(
            (
                name + "_reverse",
                train,
                test,
                make_pipeline(
                    StandardScaler(),
                    LogisticRegression(C=1.0, max_iter=5000, class_weight="balanced"),
                ),
            )
        )
    for name, train, test, clf in models:
        clf.fit(train, train_y)
        pred = clf.predict(test)
        rows.append({"model": name, **metrics(y, pred)})
        predictions.append(
            pd.DataFrame(
                {
                    "model": name,
                    "cell": source_obs.index[use].astype(str).to_numpy(),
                    "Sample": source_obs["Sample"].astype(str).to_numpy()[use],
                    "true_label": y,
                    "predicted_label": pred,
                }
            )
        )
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "reverse_luca_to_gse207817_metrics.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(
        OUT / "reverse_luca_to_gse207817_predictions.csv.gz", index=False
    )
    meta = {
        "direction": "Luca author coarse labels -> GSE207817 coarse labels",
        "target_labels_used_for_fitting": False,
        "train_n": len(train_y),
        "test_n": int(use.sum()),
        "hvg_selection": "top 2000 variance genes chosen within Luca training domain",
    }
    (OUT / "reverse_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
