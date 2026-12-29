"""Frozen foundation and expression-space baselines from GSE207817 raw UMIs."""

from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = pathlib.Path(__file__).resolve().parents[2]
DATA = ROOT / "work/wp3/gse207817_raw"
OUT = ROOT / "work/wp6/raw_reprocessing"
OUT.mkdir(parents=True, exist_ok=True)


def classifier():
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(C=1.0, max_iter=5000, class_weight="balanced"),
    )


def metric_row(model, scheme, train_test, y, pred):
    return {
        "model": model,
        "scheme": scheme,
        "train_test": train_test,
        "n": len(y),
        "accuracy": accuracy_score(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "macro_f1": f1_score(y, pred, average="macro"),
    }


def main():
    obs = pd.read_csv(DATA / "obs.csv", index_col=0)
    y = obs["cell_type"].astype(str).to_numpy()
    groups = obs["Sample"].astype(str).to_numpy()
    condition = obs["condition"].astype(str).to_numpy()
    rows, prediction_rows = [], []
    embeddings = {
        "Geneformer_rawUMI": np.load(DATA / "geneformer_embeddings.npy"),
        "scGPT_rawUMI": np.load(DATA / "scgpt_embeddings.npy"),
    }
    for model, x in embeddings.items():
        for scheme in ["stratified5", "leave_one_sample", "cross_condition"]:
            if scheme == "stratified5":
                splits = [
                    ("stratified5", f"fold{k}", tr, te)
                    for k, (tr, te) in enumerate(
                        StratifiedKFold(5, shuffle=True, random_state=0).split(x, y)
                    )
                ]
            elif scheme == "leave_one_sample":
                splits = [
                    ("leave_one_sample", f"sample_fold{k}", tr, te)
                    for k, (tr, te) in enumerate(GroupKFold(8).split(x, y, groups=groups))
                ]
            else:
                splits = []
                for train_c, test_c in [("od", "vs"), ("vs", "od")]:
                    tr = np.flatnonzero(condition == train_c)
                    te = np.flatnonzero(condition == test_c)
                    splits.append(
                        ("cross_condition", f"{train_c}_to_{test_c}", tr, te)
                    )
            full_pred = np.empty(len(y), dtype=object)
            for scheme_name, tt, tr, te in splits:
                clf = classifier()
                clf.fit(x[tr], y[tr])
                pred = clf.predict(x[te])
                full_pred[te] = pred
            if scheme != "cross_condition":
                rows.append(metric_row(model, scheme, "combined", y, full_pred))
            else:
                for train_c, test_c in [("od", "vs"), ("vs", "od")]:
                    mask = condition == test_c
                    rows.append(
                        metric_row(
                            model,
                            scheme,
                            f"{train_c}_to_{test_c}",
                            y[mask],
                            full_pred[mask],
                        )
                    )
            prediction_rows.append(
                pd.DataFrame(
                    {
                        "model": model,
                        "scheme": scheme,
                        "cell": obs.index.astype(str),
                        "true_label": y,
                        "predicted_label": full_pred,
                    }
                )
            )

    counts = sp.load_npz(DATA / "counts_raw.npz").tocsr().astype(np.float64)
    totals = np.asarray(counts.sum(axis=1)).ravel()
    inv = np.divide(10000.0, totals, out=np.zeros_like(totals), where=totals > 0)
    xlog = sp.diags(inv) @ counts
    xlog.data = np.log1p(xlog.data)
    for scheme in ["stratified5", "leave_one_sample", "cross_condition"]:
        if scheme == "stratified5":
            splits = [
                ("stratified5", f"fold{k}", tr, te)
                for k, (tr, te) in enumerate(
                    StratifiedKFold(5, shuffle=True, random_state=0).split(xlog, y)
                )
            ]
        elif scheme == "leave_one_sample":
            splits = [
                ("leave_one_sample", f"sample_fold{k}", tr, te)
                for k, (tr, te) in enumerate(
                    GroupKFold(8).split(xlog, y, groups=groups)
                )
            ]
        else:
            splits = []
            for train_c, test_c in [("od", "vs"), ("vs", "od")]:
                splits.append(
                    (
                        "cross_condition",
                        f"{train_c}_to_{test_c}",
                        np.flatnonzero(condition == train_c),
                        np.flatnonzero(condition == test_c),
                    )
                )
        full_pred = np.empty(len(y), dtype=object)
        for _, _, tr, te in splits:
            train = xlog[tr]
            means = np.asarray(train.mean(axis=0)).ravel()
            mean_sq = np.asarray(train.power(2).mean(axis=0)).ravel()
            hvg = np.argsort(-(mean_sq - means**2))[:2000]
            clf = classifier()
            clf.fit(train[:, hvg].toarray(), y[tr])
            full_pred[te] = clf.predict(xlog[te][:, hvg].toarray())
        if scheme != "cross_condition":
            rows.append(
                metric_row("HVG2000_logistic_trainfold_rawUMI", scheme, "combined", y, full_pred)
            )
        else:
            for train_c, test_c in [("od", "vs"), ("vs", "od")]:
                mask = condition == test_c
                rows.append(
                    metric_row(
                        "HVG2000_logistic_trainfold_rawUMI",
                        scheme,
                        f"{train_c}_to_{test_c}",
                        y[mask],
                        full_pred[mask],
                    )
                )
        prediction_rows.append(
            pd.DataFrame(
                {
                    "model": "HVG2000_logistic_trainfold_rawUMI",
                    "scheme": scheme,
                    "cell": obs.index.astype(str),
                    "true_label": y,
                    "predicted_label": full_pred,
                }
            )
        )
    pd.DataFrame(rows).to_csv(OUT / "gse207817_raw_frozen_metrics.csv", index=False)
    pd.concat(prediction_rows, ignore_index=True).to_csv(
        OUT / "gse207817_raw_frozen_predictions.csv.gz", index=False
    )
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
