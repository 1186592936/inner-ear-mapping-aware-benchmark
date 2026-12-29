"""Conventional baselines for directed human tissue-organoid transfer."""

from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer, StandardScaler


ROOT = pathlib.Path(__file__).resolve().parents[2]
WP3 = ROOT / "work/wp3"
OUT = ROOT / "work/wp6/baselines"


def main():
    x = sp.load_npz(WP3 / "wp3_human_combined_counts.npz").tocsr().astype(np.float64)
    obs = pd.read_csv(WP3 / "wp3_human_combined_obs.csv", index_col=0)
    y = obs["label"].astype(str).to_numpy()
    domain = obs["domain"].astype(str).to_numpy()
    rows = []
    for train_d, test_d in [("tissue", "organoid"), ("organoid", "tissue")]:
        tr = np.flatnonzero(domain == train_d)
        te = np.flatnonzero(domain == test_d)
        train = x[tr]
        means = np.asarray(train.mean(axis=0)).ravel()
        mean_sq = np.asarray(train.power(2).mean(axis=0)).ravel()
        hvg = np.argsort(-(mean_sq - means**2))[:2000]
        train_dense = train[:, hvg].toarray()
        test_dense = x[te][:, hvg].toarray()
        for name, clf in [
            (
                "HVG2000_logistic",
                make_pipeline(
                    StandardScaler(),
                    LogisticRegression(
                        C=1.0, max_iter=5000, class_weight="balanced"
                    ),
                ),
            ),
            (
                "HVG2000_KNN5_cosine",
                make_pipeline(
                    Normalizer(norm="l2"),
                    KNeighborsClassifier(
                        n_neighbors=5, metric="cosine", weights="distance"
                    ),
                ),
            ),
        ]:
            clf.fit(train_dense, y[tr])
            pred = clf.predict(test_dense)
            rows.append(
                {
                    "model": name,
                    "train_test": f"{train_d}_to_{test_d}",
                    "n": len(te),
                    "accuracy": accuracy_score(y[te], pred),
                    "balanced_accuracy": balanced_accuracy_score(y[te], pred),
                    "macro_f1": f1_score(y[te], pred, average="macro"),
                }
            )
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "human_tissue_organoid_conventional_metrics.csv", index=False)
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
