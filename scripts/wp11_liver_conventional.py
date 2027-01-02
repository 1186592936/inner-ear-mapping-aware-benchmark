"""Matched conventional baselines on the frozen 600-cell human liver benchmark."""

from __future__ import annotations

import json
import pathlib

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = pathlib.Path(__file__).resolve().parents[2]
DATA = ROOT / "work/wp11_independent_models/third_tissue_liver"


def normalize_log1p(x):
    x = x.tocsr().astype(np.float64)
    totals = np.asarray(x.sum(axis=1)).ravel()
    scale = np.divide(1e4, totals, out=np.zeros_like(totals), where=totals > 0)
    normalized = (sp.diags(scale) @ x).tocsr()
    normalized.data = np.log1p(normalized.data)
    return normalized


def top_variance(x, n=2000):
    mean = np.asarray(x.mean(axis=0)).ravel()
    mean_sq = np.asarray(x.power(2).mean(axis=0)).ravel()
    return np.argsort(-(mean_sq - np.square(mean)), kind="stable")[:n]


def metrics(y, pred):
    return {
        "accuracy": accuracy_score(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "macro_f1": f1_score(y, pred, average="macro"),
    }


def main() -> None:
    x_raw = sp.load_npz(DATA / "benchmark_counts_raw.npz").tocsr()
    obs = pd.read_csv(DATA / "benchmark_obs.csv", index_col=0)
    y = obs["BroadCellType"].astype(str).to_numpy()
    donors = obs["donor_id"].astype(str).to_numpy()
    x_norm = normalize_log1p(x_raw)
    schemes = {
        "stratified5": list(
            StratifiedKFold(5, shuffle=True, random_state=0).split(
                np.zeros(len(y)), y
            )
        ),
        "leave_donor5": list(
            GroupKFold(min(5, len(set(donors)))).split(
                np.zeros(len(y)), y, groups=donors
            )
        ),
    }
    rows, prediction_rows = [], []
    for scheme, splits in schemes.items():
        predictions = {
            "HVG-logistic": np.empty(len(y), dtype=object),
            "HVG-KNN": np.empty(len(y), dtype=object),
            "PCA50-HVG-logistic": np.empty(len(y), dtype=object),
        }
        for fold, (tr, te) in enumerate(splits):
            top = top_variance(x_norm[tr], 2000)
            xtr = x_norm[tr][:, top].toarray()
            xte = x_norm[te][:, top].toarray()
            logistic = make_pipeline(
                StandardScaler(),
                LogisticRegression(
                    C=1.0,
                    max_iter=5000,
                    class_weight="balanced",
                ),
            )
            logistic.fit(xtr, y[tr])
            predictions["HVG-logistic"][te] = logistic.predict(xte)
            knn = make_pipeline(
                StandardScaler(),
                KNeighborsClassifier(
                    n_neighbors=15,
                    weights="distance",
                    metric="cosine",
                    n_jobs=1,
                ),
            )
            knn.fit(xtr, y[tr])
            predictions["HVG-KNN"][te] = knn.predict(xte)
            pca = make_pipeline(
                StandardScaler(),
                __import__("sklearn.decomposition", fromlist=["PCA"]).PCA(
                    n_components=50, random_state=0, svd_solver="randomized"
                ),
                LogisticRegression(
                    C=1.0,
                    max_iter=5000,
                    class_weight="balanced",
                ),
            )
            pca.fit(xtr, y[tr])
            predictions["PCA50-HVG-logistic"][te] = pca.predict(xte)
            print(json.dumps({"scheme": scheme, "fold": fold, "complete": True}), flush=True)
        for model, pred in predictions.items():
            rows.append(
                {
                    "dataset": "human_liver",
                    "model": model,
                    "scheme": scheme,
                    "n": len(y),
                    **metrics(y, pred),
                }
            )
            prediction_rows.append(
                pd.DataFrame(
                    {
                        "dataset": "human_liver",
                        "model": model,
                        "scheme": scheme,
                        "cell": obs.index.astype(str),
                        "truth": y,
                        "prediction": pred,
                    }
                )
            )
    result = pd.DataFrame(rows)
    result.to_csv(DATA / "liver_conventional_metrics.csv", index=False)
    pd.concat(prediction_rows, ignore_index=True).to_csv(
        DATA / "liver_conventional_predictions.csv.gz", index=False
    )
    print(result.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
