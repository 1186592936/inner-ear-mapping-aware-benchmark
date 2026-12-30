"""Cross-tissue portability audit on Heart Cell Atlas and PBMC.

The two public datasets are used as a stress test of the mapping-aware
evaluation framework outside the inner ear.  The heart object preserves the
full transcriptome and biological donor/source structure.  The PBMC object is
a filtered 3,346-gene expression panel and is therefore used for transfer and
domain evaluation, not as a transcriptome-wide visibility denominator.
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import pickle

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier

from wp9_ncbi_human_mapping import load_ncbi_human_resolution


ROOT = pathlib.Path(__file__).resolve().parents[2]
DATA = ROOT / "work" / "data"
CROSS = DATA / "external_cross_organ"
OUT = ROOT / "work" / "wp9_cross_tissue"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 20261230


def sha256(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_vocabs() -> dict[str, tuple[str, set[str]]]:
    gf30 = pickle.load(
        open(DATA / "Geneformer_gc30M_token_dictionary.pkl", "rb")
    )
    gf104 = pickle.load(
        open(DATA / "Geneformer_gc104M_token_dictionary.pkl", "rb")
    )
    sc_whole = json.load(
        open(DATA / "scGPT_default_gene_vocab.json", encoding="utf-8")
    )
    sc_census = json.load(
        open(DATA / "scGPT_default_census_vocab.json", encoding="utf-8")
    )
    return {
        "Geneformer_gc30M": (
            "ensemble",
            {str(x) for x in gf30 if str(x).startswith("ENSG")},
        ),
        "Geneformer_gc104M": (
            "ensemble",
            {str(x) for x in gf104 if str(x).startswith("ENSG")},
        ),
        "scGPT_whole_human": ("symbol", set(sc_whole)),
        "scGPT_census": ("symbol", set(sc_census)),
    }


def _row_sums(matrix: sp.spmatrix) -> np.ndarray:
    return np.asarray(matrix.sum(axis=1)).ravel()


def normalize_log1p(matrix: sp.spmatrix) -> sp.csr_matrix:
    csr = matrix.tocsr().astype(np.float64)
    totals = _row_sums(csr)
    scale = np.divide(
        10000.0,
        totals,
        out=np.zeros_like(totals, dtype=np.float64),
        where=totals > 0,
    )
    normalized = (sp.diags(scale) @ csr).tocsr()
    normalized.data = np.log1p(normalized.data)
    return normalized


def visibility_audit(
    adata: ad.AnnData,
    dataset_name: str,
    label_column: str,
    group_columns: list[str],
    vocabs: dict[str, tuple[str, set[str]]],
    resolve_symbol,
    full_transcriptome: bool,
) -> dict:
    x = adata.X.tocsr()
    symbols = pd.Series(
        adata.var["gene_symbols"].astype(str)
        if "gene_symbols" in adata.var.columns
        else adata.var_names.astype(str),
        index=adata.var_names,
    )
    direct_ensembl = pd.Series(
        adata.var_names.astype(str), index=adata.var_names
    )
    direct_ensembl = direct_ensembl.where(
        direct_ensembl.str.startswith("ENSG"), ""
    )
    symbol_results = [resolve_symbol(symbol) for symbol in symbols]
    current_symbol = pd.Series(
        [record["current_symbol"] for record in symbol_results],
        index=adata.var_names,
    )
    resolved_ensembl = pd.Series(
        [
            direct_ensembl.iloc[i] or symbol_results[i]["ensembl_id"]
            for i in range(adata.n_vars)
        ],
        index=adata.var_names,
    )

    gene_rows = []
    total_expression = _row_sums(x)
    detected_cells = np.asarray((x > 0).sum(axis=0)).ravel()
    cell_summaries = []
    cell_frames = []

    for model, (id_type, vocab) in vocabs.items():
        if id_type == "ensemble":
            resolved = resolved_ensembl.ne("")
            visible = resolved_ensembl.isin(vocab)
            has_gene_symbol = current_symbol.ne("") | direct_ensembl.ne("")
        else:
            resolved = current_symbol.ne("")
            visible = current_symbol.isin(vocab)
            has_gene_symbol = resolved
        visible_np = visible.to_numpy(bool)
        state = np.select(
            [
                visible_np,
                resolved.to_numpy(bool),
                has_gene_symbol.to_numpy(bool),
            ],
            [
                "visible",
                "resolved_outside_vocabulary",
                "mapped_without_model_identifier",
            ],
            default="symbol_or_identifier_unresolved",
        )
        gene_counts = pd.Series(state).value_counts()
        for category, n in gene_counts.items():
            gene_rows.append(
                {
                    "dataset": dataset_name,
                    "model": model,
                    "full_transcriptome": full_transcriptome,
                    "category": category,
                    "n_genes": int(n),
                    "percent_genes": float(100 * n / adata.n_vars),
                }
            )

        visible_expression = np.asarray(x[:, visible_np].sum(axis=1)).ravel()
        expression_fraction = np.divide(
            visible_expression,
            total_expression,
            out=np.full(len(adata), np.nan, dtype=float),
            where=total_expression > 0,
        )
        visible_detected = np.asarray(
            (x[:, visible_np] > 0).sum(axis=1)
        ).ravel()
        total_detected = np.asarray((x > 0).sum(axis=1)).ravel()
        detection_fraction = np.divide(
            visible_detected,
            total_detected,
            out=np.full(len(adata), np.nan, dtype=float),
            where=total_detected > 0,
        )

        frame = pd.DataFrame(
            {
                "dataset": dataset_name,
                "cell_id": adata.obs_names.astype(str),
                "model": model,
                "label": adata.obs[label_column].astype(str).to_numpy(),
                "visible_expression_fraction": expression_fraction,
                "visible_detection_fraction": detection_fraction,
                "total_counts": total_expression,
                "detected_genes": total_detected,
                "visible_genes": visible_detected,
            }
        )
        for group_column in group_columns:
            frame[group_column] = adata.obs[group_column].astype(str).to_numpy()
        cell_frames.append(frame)

        for label, part in frame.groupby("label"):
            cell_summaries.append(
                {
                    "dataset": dataset_name,
                    "model": model,
                    "group_column": label_column,
                    "group": label,
                    "n_cells": int(len(part)),
                    "visible_expression_mean": float(
                        part["visible_expression_fraction"].mean()
                    ),
                    "visible_expression_sd": float(
                        part["visible_expression_fraction"].std(ddof=1)
                    ),
                    "visible_expression_median": float(
                        part["visible_expression_fraction"].median()
                    ),
                    "visible_detection_mean": float(
                        part["visible_detection_fraction"].mean()
                    ),
                    "visible_gene_fraction_pooled": float(
                        100 * visible_np.sum() / adata.n_vars
                    ),
                    "visible_expression_mass_pooled": float(
                        100
                        * visible_expression.sum()
                        / total_expression.sum()
                    ),
                    "visible_detection_pooled": float(
                        100 * visible_detected.sum() / total_detected.sum()
                    ),
                }
            )
        for group_column in group_columns:
            for group, part in frame.groupby(group_column):
                cell_summaries.append(
                    {
                        "dataset": dataset_name,
                        "model": model,
                        "group_column": group_column,
                        "group": group,
                        "n_cells": int(len(part)),
                        "visible_expression_mean": float(
                            part["visible_expression_fraction"].mean()
                        ),
                        "visible_expression_sd": float(
                            part["visible_expression_fraction"].std(ddof=1)
                        ),
                        "visible_expression_median": float(
                            part["visible_expression_fraction"].median()
                        ),
                        "visible_detection_mean": float(
                            part["visible_detection_fraction"].mean()
                        ),
                        "visible_gene_fraction_pooled": float(
                            100 * visible_np.sum() / adata.n_vars
                        ),
                        "visible_expression_mass_pooled": float(
                            100
                            * visible_expression.sum()
                            / total_expression.sum()
                        ),
                        "visible_detection_pooled": float(
                            100
                            * visible_detected.sum()
                            / total_detected.sum()
                        ),
                    }
                )

        print(
            dataset_name,
            model,
            "genes",
            int(visible_np.sum()),
            "expression",
            round(100 * visible_expression.sum() / total_expression.sum(), 3),
            flush=True,
        )

    pd.DataFrame(gene_rows).to_csv(
        OUT / f"{dataset_name}_gene_visibility_summary.csv", index=False
    )
    cells = pd.concat(cell_frames, ignore_index=True)
    cells.to_csv(
        OUT / f"{dataset_name}_cell_visibility.csv.gz", index=False
    )
    pd.DataFrame(cell_summaries).to_csv(
        OUT / f"{dataset_name}_visibility_groups.csv", index=False
    )
    return {
        "dataset": dataset_name,
        "n_cells": int(adata.n_obs),
        "n_genes": int(adata.n_vars),
        "full_transcriptome": full_transcriptome,
        "label_column": label_column,
        "label_counts": {
            str(k): int(v)
            for k, v in adata.obs[label_column]
            .astype(str)
            .value_counts()
            .items()
        },
    }


def balanced_stratified_sample(
    obs: pd.DataFrame,
    label_column: str,
    group_column: str,
    cap_per_class: int,
    seed: int,
) -> pd.Index:
    rng = np.random.default_rng(seed)
    chosen = []
    for _, label_frame in obs.groupby(label_column):
        group_parts = []
        for _, group in label_frame.groupby(group_column):
            order = rng.permutation(group.index.to_numpy())
            group_parts.append([x for x in order])
        selected: list = []
        while len(selected) < min(cap_per_class, len(label_frame)):
            advanced = False
            for part in group_parts:
                if part and len(selected) < cap_per_class:
                    selected.append(part.pop(0))
                    advanced = True
            if not advanced:
                break
        chosen.extend(selected)
    return pd.Index(chosen)


def variance_top_genes(
    normalized_train: sp.spmatrix, n_top: int
) -> np.ndarray:
    x = normalized_train.tocsr()
    mean = np.asarray(x.mean(axis=0)).ravel()
    mean_sq = np.asarray(x.power(2).mean(axis=0)).ravel()
    var = mean_sq - np.square(mean)
    order = np.argsort(-var, kind="stable")
    return order[: min(n_top, x.shape[1])]


def macro_balanced_accuracy(
    y_true: np.ndarray, y_pred: np.ndarray, labels: list[str]
) -> float:
    recalls = []
    for label in labels:
        mask = y_true == label
        if mask.any():
            recalls.append(float(np.mean(y_pred[mask] == label)))
    return float(np.mean(recalls))


def evaluate_splits(
    dataset_name: str,
    x_raw: sp.csr_matrix,
    obs: pd.DataFrame,
    var_names: pd.Index,
    cell_ids: pd.Index,
    label_column: str,
    group_column: str,
    split_kind: str,
    splitter,
) -> tuple[list[dict], pd.DataFrame]:
    metric_rows = []
    prediction_rows = []
    labels = sorted(obs[label_column].astype(str).unique())
    y_all = obs[label_column].astype(str).to_numpy()
    groups = obs[group_column].astype(str).to_numpy()

    splits = list(splitter.split(np.zeros(len(obs)), y_all, groups))
    for fold, (train_idx, test_idx) in enumerate(splits):
        # Require at least two classes in both partitions.
        common = sorted(set(y_all[train_idx]) & set(y_all[test_idx]))
        if len(common) < 2:
            continue
        x_train_raw = x_raw[train_idx].tocsr()
        x_test_raw = x_raw[test_idx].tocsr()
        x_train = normalize_log1p(x_train_raw)
        x_test = normalize_log1p(x_test_raw)
        top = variance_top_genes(x_train, 2000)
        xtr = x_train[:, top].tocsr()
        xte = x_test[:, top].tocsr()
        y_train, y_test = y_all[train_idx], y_all[test_idx]

        models = {
            "HVG-logistic": LogisticRegression(
                C=1.0,
                max_iter=1200,
                class_weight="balanced",
                solver="lbfgs",
                random_state=SEED,
            ),
            "HVG-KNN": KNeighborsClassifier(
                n_neighbors=min(15, len(train_idx)),
                weights="distance",
                metric="cosine",
                n_jobs=-1,
            ),
        }
        for method, model in models.items():
            model.fit(xtr, y_train)
            pred = model.predict(xte)
            ba = macro_balanced_accuracy(y_test, pred, common)
            macro_f1 = f1_score(
                y_test, pred, labels=common, average="macro", zero_division=0
            )
            metric_rows.append(
                {
                    "dataset": dataset_name,
                    "split_type": split_kind,
                    "fold": fold,
                    "method": method,
                    "input_space": "raw-count normalization and within-fold HVG",
                    "n_train": int(len(train_idx)),
                    "n_test": int(len(test_idx)),
                    "n_common_classes": int(len(common)),
                    "balanced_accuracy": ba,
                    "macro_f1": float(macro_f1),
                }
            )
            for cid, truth, predicted in zip(
                cell_ids[test_idx], y_test, pred
            ):
                prediction_rows.append(
                    {
                        "dataset": dataset_name,
                        "split_type": split_kind,
                        "fold": fold,
                        "method": method,
                        "cell_id": str(cid),
                        "truth": truth,
                        "prediction": predicted,
                    }
                )

        pca = PCA(
            n_components=min(50, max(2, xtr.shape[1] - 1)),
            svd_solver="randomized",
            random_state=SEED,
        )
        z_train = pca.fit_transform(xtr.toarray().astype(np.float32))
        z_test = pca.transform(xte.toarray().astype(np.float32))
        z_model = LogisticRegression(
            C=1.0,
            max_iter=1200,
            class_weight="balanced",
            solver="lbfgs",
            random_state=SEED,
        )
        z_model.fit(z_train, y_train)
        pred = z_model.predict(z_test)
        ba = macro_balanced_accuracy(y_test, pred, common)
        macro_f1 = f1_score(
            y_test, pred, labels=common, average="macro", zero_division=0
        )
        metric_rows.append(
            {
                "dataset": dataset_name,
                "split_type": split_kind,
                "fold": fold,
                "method": "PCA50-HVG-logistic",
                "input_space": "within-fold dense PCA50 of normalized HVGs",
                "n_train": int(len(train_idx)),
                "n_test": int(len(test_idx)),
                "n_common_classes": int(len(common)),
                "balanced_accuracy": ba,
                "macro_f1": float(macro_f1),
            }
        )
        for cid, truth, predicted in zip(cell_ids[test_idx], y_test, pred):
            prediction_rows.append(
                {
                    "dataset": dataset_name,
                    "split_type": split_kind,
                    "fold": fold,
                    "method": "PCA50-HVG-logistic",
                    "cell_id": str(cid),
                    "truth": truth,
                    "prediction": predicted,
                }
            )
        print(
            dataset_name,
            split_kind,
            "fold",
            fold,
            "complete",
            "train/test",
            len(train_idx),
            len(test_idx),
            flush=True,
        )
    return metric_rows, prediction_rows


def main() -> None:
    vocabs = load_vocabs()
    resolve_symbol = load_ncbi_human_resolution()
    metrics: list[dict] = []
    predictions: list[dict] = []
    data_cards = []

    heart_path = CROSS / "hca_subsampled_20k.h5ad"
    heart = ad.read_h5ad(heart_path)
    data_cards.append(
        {
            "dataset": "Heart Cell Atlas subsampled",
            "path": str(heart_path),
            "sha256": sha256(heart_path),
            "bytes": heart_path.stat().st_size,
            "n_cells": int(heart.n_obs),
            "n_genes": int(heart.n_vars),
            "raw_integer_counts": bool(
                np.allclose(heart.X.data, np.rint(heart.X.data))
            ),
            "n_donors": int(heart.obs["donor"].nunique()),
            "n_samples": int(heart.obs["sample"].nunique()),
            "sources": {
                str(k): int(v)
                for k, v in heart.obs["source"].value_counts().items()
            },
            "provenance": "scvi-tools 1.5.3 heart_cell_atlas_subsampled; Heart Cell Atlas",
            "role": "full-transcriptome cross-tissue mapping and transfer audit",
        }
    )
    heart_card = visibility_audit(
        heart,
        "heart",
        "cell_type",
        ["donor", "sample", "source", "region"],
        vocabs,
        resolve_symbol,
        full_transcriptome=True,
    )
    heart_card.update(
        {"n_donors": int(heart.obs["donor"].nunique()),
         "n_samples": int(heart.obs["sample"].nunique()),
         "sources": heart.obs["source"].value_counts().to_dict()}
    )
    heart_keep = (
        heart.obs["cell_type"].astype(str).ne("NotAssigned")
        & heart.obs["cell_type"].astype(str).ne("doublets")
    )
    type_counts = heart.obs.loc[heart_keep, "cell_type"].value_counts()
    admissible = sorted(type_counts[type_counts >= 100].index.astype(str))
    heart_keep &= heart.obs["cell_type"].astype(str).isin(admissible)
    heart_obs_all = heart.obs.loc[heart_keep].copy()
    heart_selected = balanced_stratified_sample(
        heart_obs_all, "cell_type", "donor", 400, SEED
    )
    heart_obs = heart_obs_all.loc[heart_selected].copy()
    heart_positions = heart.obs.index.get_indexer(heart_selected)
    if (heart_positions < 0).any() or len(set(heart_positions)) != len(heart_positions):
        raise ValueError("Heart selected-cell indices did not resolve uniquely")
    x_heart = heart.X[heart_positions].tocsr()

    pb_path = CROSS / "pbmc_12039.h5ad"
    pb = ad.read_h5ad(pb_path)
    data_cards.append(
        {
            "dataset": "PBMC combined 4K and 8K",
            "path": str(pb_path),
            "sha256": sha256(pb_path),
            "bytes": pb_path.stat().st_size,
            "n_cells": int(pb.n_obs),
            "n_genes": int(pb.n_vars),
            "raw_integer_counts": bool(np.allclose(pb.X.data, np.rint(pb.X.data))),
            "batches": {
                str(k): int(v) for k, v in pb.obs["batch"].value_counts().items()
            },
            "provenance": "scvi-tools 1.5.3 pbmc_dataset; Cell Ranger processed 4K/8K PBMC",
            "role": "filtered-panel cross-tissue transfer audit",
            "gene_panel_scope": "3,346 preselected genes; not a transcriptome-wide visibility denominator",
        }
    )
    pb_card = visibility_audit(
        pb,
        "pbmc",
        "str_labels",
        ["batch"],
        vocabs,
        resolve_symbol,
        full_transcriptome=False,
    )
    pb_card["batches"] = pb.obs["batch"].value_counts().to_dict()
    # "Other" is an explicitly unresolved benchmark class.
    pb_keep = pb.obs["str_labels"].astype(str).ne("Other")
    pb_obs_all = pb.obs.loc[pb_keep].copy()
    pb_selected = balanced_stratified_sample(
        pb_obs_all, "str_labels", "batch", 500, SEED
    )
    pb_obs = pb_obs_all.loc[pb_selected].copy()
    pb_positions = pb.obs.index.get_indexer(pb_selected)
    if (pb_positions < 0).any() or len(set(pb_positions)) != len(pb_positions):
        raise ValueError("PBMC selected-cell indices did not resolve uniquely")
    x_pb = pb.X[pb_positions].tocsr()

    heart_random = StratifiedKFold(
        n_splits=5, shuffle=True, random_state=SEED
    )
    heart_donor = GroupKFold(
        n_splits=min(5, heart_obs["donor"].nunique())
    )
    heart_source = GroupKFold(
        n_splits=min(3, heart_obs["source"].nunique())
    )
    for kind, splitter in [
        ("random_stratified5", heart_random),
        ("leave_donor_group5", heart_donor),
        ("leave_source_group3", heart_source),
    ]:
        rows, preds = evaluate_splits(
            "heart",
            x_heart,
            heart_obs,
            heart.var_names,
            heart_obs.index,
            "cell_type",
            "donor" if kind != "leave_source_group3" else "source",
            kind,
            splitter,
        )
        metrics.extend(rows)
        predictions.extend(preds)

    pb_random = StratifiedKFold(
        n_splits=5, shuffle=True, random_state=SEED
    )
    pb_batch = GroupKFold(n_splits=2)
    for kind, splitter in [
        ("random_stratified5", pb_random),
        ("leave_batch2", pb_batch),
    ]:
        rows, preds = evaluate_splits(
            "pbmc",
            x_pb,
            pb_obs,
            pb.var_names,
            pb_obs.index,
            "str_labels",
            "batch",
            kind,
            splitter,
        )
        metrics.extend(rows)
        predictions.extend(preds)

    metrics_frame = pd.DataFrame(metrics)
    metrics_frame.to_csv(OUT / "cross_tissue_conventional_metrics.csv", index=False)
    summary = (
        metrics_frame.groupby(["dataset", "split_type", "method"])
        .agg(
            folds=("balanced_accuracy", "count"),
            balanced_accuracy_mean=("balanced_accuracy", "mean"),
            balanced_accuracy_sd=("balanced_accuracy", "std"),
            macro_f1_mean=("macro_f1", "mean"),
        )
        .reset_index()
    )
    summary.to_csv(OUT / "cross_tissue_conventional_summary.csv", index=False)
    pd.DataFrame(predictions).to_csv(
        OUT / "cross_tissue_conventional_predictions.csv.gz", index=False
    )

    heart_benchmark = heart_obs.copy()
    heart_benchmark.insert(0, "cell_id", heart_obs.index.astype(str))
    heart_benchmark.to_csv(OUT / "heart_benchmark_selected_cells.csv")
    pb_benchmark = pb_obs.copy()
    pb_benchmark.insert(0, "cell_id", pb_obs.index.astype(str))
    pb_benchmark.to_csv(OUT / "pbmc_benchmark_selected_cells.csv")
    np.save(
        OUT / "heart_benchmark_row_positions.npy", np.asarray(heart_positions)
    )
    np.save(OUT / "pbmc_benchmark_row_positions.npy", np.asarray(pb_positions))

    card = {
        "status": "completed_conventional_and_visibility",
        "seed": SEED,
        "fixed_gene_number": 2000,
        "primary_balanced_accuracy": "unweighted mean of per-class recall",
        "datasets": data_cards,
        "visibility": {"heart": heart_card, "pbmc": pb_card},
        "selected_benchmark_cells": {
            "heart": int(len(heart_obs)),
            "pbmc": int(len(pb_obs)),
        },
        "interpretation_constraints": [
            "PBMC uses a preselected 3,346-gene panel and cannot define transcriptome-wide visibility.",
            "Source, donor and batch distinctions describe these deposited datasets.",
            "Cross-tissue results test portability of the audit and are not inner-ear cohorts.",
        ],
    }
    (OUT / "cross_tissue_audit_manifest.json").write_text(
        json.dumps(card, indent=2), encoding="utf-8"
    )
    print(json.dumps(card, indent=2), flush=True)


if __name__ == "__main__":
    main()
