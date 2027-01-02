"""Evaluate new-family frozen embeddings with the exact GSE207817 raw-UMI splits."""

from __future__ import annotations

import argparse
import pathlib

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = pathlib.Path(__file__).resolve().parents[2]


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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--embeddings", type=pathlib.Path, required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument(
        "--data-dir",
        type=pathlib.Path,
        default=ROOT / "work/wp3/gse207817_raw",
    )
    parser.add_argument(
        "--output-prefix",
        type=pathlib.Path,
        required=True,
    )
    args = parser.parse_args()
    obs = pd.read_csv(args.data_dir / "obs.csv", index_col=0)
    x = np.load(args.embeddings)
    if len(x) != len(obs):
        raise ValueError(f"Embedding rows {len(x)} != metadata rows {len(obs)}")
    if not np.isfinite(x).all():
        raise ValueError("Embeddings contain non-finite values")
    y = obs["cell_type"].astype(str).to_numpy()
    groups = obs["Sample"].astype(str).to_numpy()
    condition = obs["condition"].astype(str).to_numpy()
    rows, prediction_rows = [], []
    for scheme in ["stratified5", "leave_one_sample", "cross_condition"]:
        if scheme == "stratified5":
            splits = [
                (f"fold{k}", tr, te)
                for k, (tr, te) in enumerate(
                    StratifiedKFold(5, shuffle=True, random_state=0).split(x, y)
                )
            ]
        elif scheme == "leave_one_sample":
            splits = [
                (f"sample_fold{k}", tr, te)
                for k, (tr, te) in enumerate(
                    GroupKFold(8).split(x, y, groups=groups)
                )
            ]
        else:
            splits = [
                (
                    f"{train_c}_to_{test_c}",
                    np.flatnonzero(condition == train_c),
                    np.flatnonzero(condition == test_c),
                )
                for train_c, test_c in [("od", "vs"), ("vs", "od")]
            ]
        full_pred = np.empty(len(y), dtype=object)
        for train_test, tr, te in splits:
            model = classifier()
            model.fit(x[tr], y[tr])
            full_pred[te] = model.predict(x[te])
            if scheme == "cross_condition":
                rows.append(
                    metric_row(
                        args.model_name,
                        scheme,
                        train_test,
                        y[te],
                        full_pred[te],
                    )
                )
        if scheme != "cross_condition":
            rows.append(
                metric_row(
                    args.model_name, scheme, "combined", y, full_pred
                )
            )
        prediction_rows.append(
            pd.DataFrame(
                {
                    "model": args.model_name,
                    "scheme": scheme,
                    "cell": obs.index.astype(str),
                    "true_label": y,
                    "predicted_label": full_pred,
                }
            )
        )
    metrics = pd.DataFrame(rows)
    predictions = pd.concat(prediction_rows, ignore_index=True)
    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(str(args.output_prefix) + "_metrics.csv", index=False)
    predictions.to_csv(
        str(args.output_prefix) + "_predictions.csv.gz", index=False
    )
    print(metrics.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
