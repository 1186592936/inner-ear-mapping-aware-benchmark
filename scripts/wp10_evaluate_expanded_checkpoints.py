"""Evaluate expanded checkpoint cohort on mouse301 and human raw-UMI tasks."""

from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer, StandardScaler


ROOT = pathlib.Path(__file__).resolve().parents[2]
WP2 = ROOT / "work/wp2"
WP3 = ROOT / "work/wp3"
WP10 = ROOT / "work/wp10_checkpoint_expansion"
OUT = WP10 / "evaluation"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "work/scripts"))
from wp2_evaluate import bootstrap_metrics, load_pheno  # noqa: E402


MOUSE_MODELS = {
    "Geneformer-V1-10M": WP2 / "geneformer_v1_10m_embeddings_ncbi301.npy",
    "Geneformer-V2-104M": WP2 / "geneformer_v2_104m_embeddings_ncbi301.npy",
    "Geneformer-V2-316M": WP2 / "geneformer_v2_316m_embeddings_ncbi301.npy",
    "scGPT whole-human": WP2 / "scgpt_whole_human_embeddings_ncbi301.npy",
    "scGPT brain": WP2 / "scgpt_brain_embeddings_ncbi301.npy",
}
HUMAN_MODELS = {
    "Geneformer-V1-10M": WP10 / "embeddings/geneformer_v1_10m_human1677_embeddings.npy",
    "Geneformer-V2-104M": WP3 / "gse207817_raw/geneformer_embeddings.npy",
    "Geneformer-V2-316M": WP10 / "embeddings/geneformer_v2_316m_human1677_embeddings.npy",
    "scGPT whole-human": WP3 / "gse207817_raw/scgpt_embeddings.npy",
    "scGPT brain": WP10 / "embeddings/scgpt_brain_human1677_embeddings.npy",
}


def classifiers():
    return {
        "logreg_balanced": make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=1.0,
                max_iter=5000,
                class_weight="balanced",
                solver="lbfgs",
            ),
        ),
        "knn5_cosine": make_pipeline(
            Normalizer(norm="l2"),
            KNeighborsClassifier(
                n_neighbors=5, metric="cosine", weights="distance"
            ),
        ),
    }


def metric_row(
    dataset, model, scheme, train_test, y_true, y_pred, bootstrap=True
):
    row = {
        "dataset": dataset,
        "model": model,
        "scheme": scheme,
        "train_test": train_test,
        "n": int(len(y_true)),
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
    }
    if bootstrap:
        row.update(bootstrap_metrics(np.asarray(y_true), np.asarray(y_pred)))
    return row


def runs_for_scheme(
    embedding,
    y,
    groups,
    condition,
    scheme,
):
    if scheme == "stratified5":
        return [
            ("stratified5", np.asarray(tr), np.asarray(te))
            for tr, te in StratifiedKFold(
                5, shuffle=True, random_state=0
            ).split(embedding, y)
        ]
    if scheme == "leave_one_sample":
        return [
            ("leave_one_sample", np.asarray(tr), np.asarray(te))
            for tr, te in GroupKFold(8).split(embedding, y, groups=groups)
        ]
    if scheme == "cross_condition":
        return [
            (
                f"{train_c}_to_{test_c}",
                np.flatnonzero(condition == train_c),
                np.flatnonzero(condition == test_c),
            )
            for train_c, test_c in [("od", "vs"), ("vs", "od")]
        ]
    raise ValueError(scheme)


def evaluate_dataset(
    dataset,
    embeddings,
    y,
    groups,
    condition,
    schemes,
):
    metrics = []
    predictions = []
    for model, path in embeddings.items():
        if not path.exists():
            raise FileNotFoundError(path)
        embedding = np.load(path)
        if len(embedding) != len(y) or not np.isfinite(embedding).all():
            raise ValueError(f"{dataset}/{model}: invalid embedding")
        for classifier_name, classifier in classifiers().items():
            for scheme in schemes:
                splits = runs_for_scheme(
                    embedding, y, groups, condition, scheme
                )
                full_pred = np.empty(len(y), dtype=object)
                covered = np.zeros(len(y), dtype=bool)
                for train_test, tr, te in splits:
                    model_fit = classifier
                    model_fit.fit(embedding[tr], y[tr])
                    pred = model_fit.predict(embedding[te])
                    full_pred[te] = pred
                    covered[te] = True
                    if scheme == "cross_condition":
                        metrics.append(
                            metric_row(
                                dataset,
                                f"{model}|{classifier_name}",
                                scheme,
                                train_test,
                                y[te],
                                pred,
                                bootstrap=False,
                            )
                        )
                if not covered.all():
                    raise ValueError(f"{dataset}/{scheme}: incomplete folds")
                if scheme != "cross_condition":
                    metrics.append(
                        metric_row(
                            dataset,
                            f"{model}|{classifier_name}",
                            scheme,
                            "combined",
                            y,
                            full_pred,
                            bootstrap=True,
                        )
                    )
                predictions.append(
                    pd.DataFrame(
                        {
                            "dataset": dataset,
                            "model": model,
                            "classifier": classifier_name,
                            "scheme": scheme,
                            "cell": np.arange(len(y), dtype=int),
                            "true_label": y,
                            "predicted_label": full_pred,
                        }
                    )
                )
    return metrics, predictions


def paired_bootstrap(prediction_frame: pd.DataFrame) -> list[dict]:
    rows = []
    families = [
        ("Geneformer-V1-10M", "Geneformer-V2-104M"),
        ("Geneformer-V2-316M", "Geneformer-V2-104M"),
        ("scGPT brain", "scGPT whole-human"),
    ]
    rng = np.random.default_rng(0)
    for dataset in prediction_frame.dataset.unique():
        for classifier in prediction_frame.classifier.unique():
            for scheme in prediction_frame.scheme.unique():
                part = prediction_frame[
                    (prediction_frame.dataset == dataset)
                    & (prediction_frame.classifier == classifier)
                    & (prediction_frame.scheme == scheme)
                ]
                for candidate, anchor in families:
                    left = part[part.model == candidate]
                    right = part[part.model == anchor]
                    if right.empty:
                        continue
                    if left.empty:
                        continue
                    if not np.array_equal(
                        left.sort_values("cell").true_label.to_numpy(),
                        right.sort_values("cell").true_label.to_numpy(),
                    ):
                        raise ValueError("Paired predictions have different cells")
                    left = left.sort_values("cell")
                    right = right.sort_values("cell")
                    yt = left.true_label.to_numpy()
                    correct_left = (
                        left.predicted_label.to_numpy() == yt
                    ).astype(float)
                    correct_right = (
                        right.predicted_label.to_numpy() == yt
                    ).astype(float)
                    classes = np.unique(yt)
                    class_indices = [np.flatnonzero(yt == c) for c in classes]
                    deltas = []
                    for _ in range(2000):
                        idx = np.concatenate(
                            [
                                rng.choice(ids, len(ids), replace=True)
                                for ids in class_indices
                            ]
                        )
                        recalls_left = np.mean(
                            [
                                correct_left[idx][yt[idx] == c].mean()
                                for c in classes
                            ]
                        )
                        recalls_right = np.mean(
                            [
                                correct_right[idx][yt[idx] == c].mean()
                                for c in classes
                            ]
                        )
                        deltas.append(100 * (recalls_left - recalls_right))
                    rows.append(
                        {
                            "dataset": dataset,
                            "classifier": classifier,
                            "scheme": scheme,
                            "candidate": candidate,
                            "anchor": anchor,
                            "delta_pp": float(np.mean(deltas)),
                            "ci95_low_pp": float(np.quantile(deltas, 0.025)),
                            "ci95_high_pp": float(np.quantile(deltas, 0.975)),
                        }
                    )
    return rows


def main() -> None:
    pheno = load_pheno()
    y_mouse = np.asarray(pheno["GroupID"].astype(str))
    mouse_metrics, mouse_preds = evaluate_dataset(
        "GSE71982 mouse301",
        MOUSE_MODELS,
        y_mouse,
        groups=np.arange(len(y_mouse)).astype(str),
        condition=np.array([""] * len(y_mouse)),
        schemes=["stratified5"],
    )
    obs = pd.read_csv(
        WP3 / "gse207817_raw/obs.csv", index_col=0
    )
    y_human = obs["cell_type"].astype(str).to_numpy()
    human_metrics, human_preds = evaluate_dataset(
        "GSE207817 human raw UMI",
        HUMAN_MODELS,
        y_human,
        groups=obs["Sample"].astype(str).to_numpy(),
        condition=obs["condition"].astype(str).to_numpy(),
        schemes=["stratified5", "leave_one_sample", "cross_condition"],
    )
    pd.DataFrame(mouse_metrics).to_csv(
        OUT / "expanded_checkpoint_mouse301_metrics.csv", index=False
    )
    pd.DataFrame(human_metrics).to_csv(
        OUT / "expanded_checkpoint_human1677_metrics.csv", index=False
    )
    mouse_df = pd.concat(mouse_preds, ignore_index=True)
    human_df = pd.concat(human_preds, ignore_index=True)
    mouse_df.to_csv(
        OUT / "expanded_checkpoint_mouse301_predictions.csv.gz",
        index=False,
    )
    human_df.to_csv(
        OUT / "expanded_checkpoint_human1677_predictions.csv.gz",
        index=False,
    )
    paired = paired_bootstrap(pd.concat([mouse_df, human_df], ignore_index=True))
    pd.DataFrame(paired).to_csv(
        OUT / "expanded_checkpoint_paired_bootstrap.csv", index=False
    )
    summary = (
        pd.DataFrame(mouse_metrics + human_metrics)
        .groupby(["dataset", "model", "scheme"])
        .agg(
            rows=("balanced_accuracy", "count"),
            balanced_accuracy_mean=("balanced_accuracy", "mean"),
            macro_f1_mean=("macro_f1", "mean"),
        )
        .reset_index()
        .sort_values(["dataset", "scheme", "balanced_accuracy_mean"])
    )
    summary.to_csv(
        OUT / "expanded_checkpoint_metrics_summary.csv", index=False
    )
    (OUT / "expanded_checkpoint_evaluation_complete.json").write_text(
        json.dumps(
            {
                "status": "complete",
                "models": sorted(MOUSE_MODELS),
                "mouse_models": len(MOUSE_MODELS),
                "human_models": len(HUMAN_MODELS),
                "mouse_cells": len(y_mouse),
                "human_cells": len(y_human),
                "classifiers": ["balanced logistic", "cosine KNN5"],
                "mouse_schemes": ["stratified5"],
                "human_schemes": [
                    "stratified5",
                    "leave_one_sample",
                    "cross_condition",
                ],
                "paired_bootstrap_resamples": 2000,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
