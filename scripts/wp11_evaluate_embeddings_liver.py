"""Evaluate frozen scFoundation embeddings on the 600-cell human liver benchmark."""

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
DEFAULT_DATA = ROOT / "work/wp11_independent_models/third_tissue_liver"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--embeddings", type=pathlib.Path, required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--output-prefix", type=pathlib.Path, required=True)
    parser.add_argument("--data-dir", type=pathlib.Path, default=DEFAULT_DATA)
    args = parser.parse_args()
    x = np.load(args.embeddings)
    obs = pd.read_csv(args.data_dir / "benchmark_obs.csv", index_col=0)
    if len(x) != len(obs) or not np.isfinite(x).all():
        raise ValueError("Embedding shape or finiteness validation failed")
    y = obs["BroadCellType"].astype(str).to_numpy()
    donors = obs["donor_id"].astype(str).to_numpy()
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
        predicted = np.empty(len(y), dtype=object)
        for tr, te in splits:
            model = make_pipeline(
                StandardScaler(),
                LogisticRegression(
                    C=1.0,
                    max_iter=5000,
                    class_weight="balanced",
                ),
            )
            model.fit(x[tr], y[tr])
            predicted[te] = model.predict(x[te])
        rows.append(
            {
                "dataset": "human_liver",
                "model": args.model_name,
                "scheme": scheme,
                "n": len(y),
                "accuracy": accuracy_score(y, predicted),
                "balanced_accuracy": balanced_accuracy_score(y, predicted),
                "macro_f1": f1_score(y, predicted, average="macro"),
            }
        )
        prediction_rows.append(
            pd.DataFrame(
                {
                    "dataset": "human_liver",
                    "model": args.model_name,
                    "scheme": scheme,
                    "cell": obs.index.astype(str),
                    "truth": y,
                    "prediction": predicted,
                }
            )
        )
    metrics = pd.DataFrame(rows)
    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(str(args.output_prefix) + "_metrics.csv", index=False)
    pd.concat(prediction_rows, ignore_index=True).to_csv(
        str(args.output_prefix) + "_predictions.csv.gz", index=False
    )
    print(metrics.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
