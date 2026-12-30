"""Evaluate frozen foundation-model embeddings on the cross-tissue splits."""

from __future__ import annotations

import json
import pathlib

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer, StandardScaler


ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "work/wp9_cross_tissue"
EMB = OUT / "embeddings"
SEED = 20261230


def macro_balanced_accuracy(
    y_true: np.ndarray, y_pred: np.ndarray, labels: list[str]
) -> float:
    recalls = []
    for label in labels:
        mask = y_true == label
        if mask.any():
            recalls.append(float(np.mean(y_pred[mask] == label)))
    return float(np.mean(recalls))


def classifiers() -> dict:
    return {
        "frozen-logistic": make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=1.0,
                max_iter=5000,
                class_weight="balanced",
                solver="lbfgs",
                random_state=SEED,
            ),
        ),
        "frozen-cosine-knn5": make_pipeline(
            Normalizer(norm="l2"),
            KNeighborsClassifier(
                n_neighbors=5, metric="cosine", weights="distance"
            ),
        ),
    }


def evaluate(
    dataset: str,
    model: str,
    embedding: np.ndarray,
    obs: pd.DataFrame,
    label_column: str,
    split_type: str,
    splitter,
    group_column: str,
) -> list[dict]:
    labels = obs[label_column].astype(str).to_numpy()
    groups = obs[group_column].astype(str).to_numpy()
    rows = []
    for fold, (train_idx, test_idx) in enumerate(
        splitter.split(np.zeros(len(obs)), labels, groups)
    ):
        common = sorted(set(labels[train_idx]) & set(labels[test_idx]))
        if len(common) < 2:
            continue
        for classifier_name, classifier in classifiers().items():
            classifier.fit(embedding[train_idx], labels[train_idx])
            pred = classifier.predict(embedding[test_idx])
            rows.append(
                {
                    "dataset": dataset,
                    "split_type": split_type,
                    "fold": fold,
                    "method": f"{model}-{classifier_name}",
                    "model": model,
                    "classifier": classifier_name,
                    "n_train": int(len(train_idx)),
                    "n_test": int(len(test_idx)),
                    "n_common_classes": int(len(common)),
                    "balanced_accuracy": macro_balanced_accuracy(
                        labels[test_idx], pred, common
                    ),
                    "macro_f1": float(
                        f1_score(
                            labels[test_idx],
                            pred,
                            labels=common,
                            average="macro",
                            zero_division=0,
                        )
                    ),
                }
            )
    return rows


def main() -> None:
    all_rows = []
    for dataset, label_column, splits in [
        (
            "heart",
            "cell_type",
            [
                ("random_stratified5", "donor", StratifiedKFold(5, shuffle=True, random_state=SEED)),
                ("leave_donor_group5", "donor", GroupKFold(5)),
                ("leave_source_group3", "source", GroupKFold(3)),
            ],
        ),
        (
            "pbmc",
            "str_labels",
            [
                ("random_stratified5", "batch", StratifiedKFold(5, shuffle=True, random_state=SEED)),
                ("leave_batch2", "batch", GroupKFold(2)),
            ],
        ),
    ]:
        obs = pd.read_csv(OUT / f"{dataset}_benchmark_selected_cells.csv", index_col=0)
        for model in ["geneformer", "scgpt"]:
            embedding_path = EMB / f"{dataset}_{model}_embeddings.npy"
            if not embedding_path.exists():
                raise FileNotFoundError(embedding_path)
            embedding = np.load(embedding_path)
            if len(embedding) != len(obs):
                raise ValueError(
                    f"{dataset}/{model}: {len(embedding)} rows for {len(obs)} cells"
                )
            if not np.isfinite(embedding).all():
                raise ValueError(f"{dataset}/{model}: non-finite values")
            for split_type, group_column, splitter in splits:
                rows = evaluate(
                    dataset,
                    model,
                    embedding,
                    obs,
                    label_column,
                    split_type,
                    splitter,
                    group_column,
                )
                all_rows.extend(rows)
                print(dataset, model, split_type, "complete", flush=True)

    metrics = pd.DataFrame(all_rows)
    metrics.to_csv(OUT / "cross_tissue_foundation_metrics.csv", index=False)
    summary = (
        metrics.groupby(["dataset", "split_type", "method"])
        .agg(
            folds=("balanced_accuracy", "count"),
            balanced_accuracy_mean=("balanced_accuracy", "mean"),
            balanced_accuracy_sd=("balanced_accuracy", "std"),
            macro_f1_mean=("macro_f1", "mean"),
        )
        .reset_index()
    )
    summary.to_csv(OUT / "cross_tissue_foundation_summary.csv", index=False)

    conventional = pd.read_csv(OUT / "cross_tissue_conventional_metrics.csv")
    combined = pd.concat(
        [
            conventional[
                [
                    "dataset",
                    "split_type",
                    "fold",
                    "method",
                    "balanced_accuracy",
                    "macro_f1",
                ]
            ],
            metrics[
                [
                    "dataset",
                    "split_type",
                    "fold",
                    "method",
                    "balanced_accuracy",
                    "macro_f1",
                ]
            ],
        ],
        ignore_index=True,
    )
    combined.to_csv(OUT / "cross_tissue_all_metrics.csv", index=False)
    combined_summary = (
        combined.groupby(["dataset", "split_type", "method"])
        .agg(
            folds=("balanced_accuracy", "count"),
            balanced_accuracy_mean=("balanced_accuracy", "mean"),
            balanced_accuracy_sd=("balanced_accuracy", "std"),
            macro_f1_mean=("macro_f1", "mean"),
        )
        .reset_index()
        .sort_values(["dataset", "split_type", "balanced_accuracy_mean"], ascending=[True, True, False])
    )
    combined_summary.to_csv(OUT / "cross_tissue_all_summary.csv", index=False)
    (OUT / "cross_tissue_foundation_evaluation_complete.json").write_text(
        json.dumps(
            {
                "status": "complete",
                "models": ["Geneformer-V2-104M", "scGPT whole-human"],
                "contexts": {
                    "Geneformer-V2-104M": "frozen embedding, up to 510 ranked gene tokens",
                    "scGPT whole-human": "frozen embedding, up to 1200 tokens",
                },
                "classifiers": ["balanced logistic", "cosine KNN5"],
                "n_metric_rows": len(metrics),
                "all_finite": bool(np.isfinite(metrics["balanced_accuracy"]).all()),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(combined_summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
