"""Evaluate source-trained label transfer on the independent adult Luca cohort."""

from __future__ import annotations

import json
import pathlib

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    recall_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = pathlib.Path(__file__).resolve().parents[2]
WP3 = ROOT / "work/wp3"
OUT = WP3 / "luca_external_raw"
SOURCE_RAW = WP3 / "gse207817_raw"
EXTERNAL_OUT = ROOT / "work/wp6/raw_reprocessing"
EXTERNAL_OUT.mkdir(parents=True, exist_ok=True)


def metrics(y, pred):
    return {
        "n": int(len(y)),
        "accuracy": accuracy_score(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "macro_f1": f1_score(y, pred, average="macro"),
        "hair_recall": recall_score(
            y, pred, labels=["Hair", "Supporting"], average=None
        )[0],
        "supporting_recall": recall_score(
            y, pred, labels=["Hair", "Supporting"], average=None
        )[1],
    }


def prepare_baseline_features():
    source_x = sp.load_npz(SOURCE_RAW / "counts_raw.npz").tocsr().astype(np.float64)
    source_totals = np.asarray(source_x.sum(axis=1)).ravel()
    source_inv = np.divide(10000.0, source_totals, out=np.zeros_like(source_totals), where=source_totals > 0)
    source_x = sp.diags(source_inv) @ source_x
    source_x.data = np.log1p(source_x.data)
    source_obs = pd.read_csv(SOURCE_RAW / "obs.csv", index_col=0)
    source_var = pd.read_csv(SOURCE_RAW / "var.csv", index_col=0)
    source_symbols = source_var["gene_symbol"].astype(str).to_numpy()
    use = source_obs["cell_type"].astype(str).ne("Hair cell precursors").to_numpy()
    source_y = np.where(
        source_obs["cell_type"].astype(str).str.contains("HC").to_numpy(),
        "Hair",
        "Supporting",
    )
    counts = sp.load_npz(OUT / "counts_raw.npz").tocsr().astype(np.float64)
    totals = np.asarray(counts.sum(axis=1)).ravel()
    inv = np.divide(
        10000.0,
        totals,
        out=np.zeros_like(totals),
        where=totals > 0,
    )
    normalized = sp.diags(inv) @ counts
    normalized.data = np.log1p(normalized.data)
    luca_var = pd.read_csv(OUT / "var.csv", index_col=0)
    luca_symbols = luca_var["gene_symbol"].astype(str).to_numpy()
    luca_symbol_to_idx = {}
    for index, symbol in enumerate(luca_symbols):
        luca_symbol_to_idx.setdefault(symbol, index)
    source_candidates = sorted(set(source_symbols) & set(luca_symbol_to_idx))
    source_index = {symbol: index for index, symbol in enumerate(source_symbols)}
    candidate_source_idx = np.array(
        [source_index[x] for x in source_candidates], dtype=int
    )
    xc = source_x[use][:, candidate_source_idx].astype(np.float64)
    means = np.asarray(xc.mean(axis=0)).ravel()
    mean_squares = np.asarray(xc.power(2).mean(axis=0)).ravel()
    variances = mean_squares - means**2
    top = np.argsort(-variances)[:2000]
    selected = [source_candidates[i] for i in top]
    xs = source_x[use][:, [source_index[x] for x in selected]].toarray()
    xe = normalized[:, [luca_symbol_to_idx[x] for x in selected]].toarray()
    return xs, xe, source_y[use], selected


def main():
    source_obs = pd.read_csv(SOURCE_RAW / "obs.csv", index_col=0)
    source_obs["coarse_label"] = np.where(
        source_obs["cell_type"].astype(str).str.contains("HC"),
        "Hair",
        "Supporting",
    )
    source_use = source_obs["cell_type"].astype(str).ne(
        "Hair cell precursors"
    ).to_numpy()
    source_y = source_obs.loc[source_use, "coarse_label"].to_numpy()
    luca_obs = pd.read_csv(OUT / "obs.csv", index_col=0)
    external_y = luca_obs["coarse_label"].astype(str).to_numpy()
    groups = luca_obs["raw_sample"].astype(str).to_numpy()
    samples = groups.copy()

    xs, xe, y_hvg, selected_genes = prepare_baseline_features()
    models = [
        (
            "HVG2000_logistic",
            xs,
            xe,
            y_hvg,
            make_pipeline(
                StandardScaler(),
                LogisticRegression(
                    C=1.0, max_iter=5000, class_weight="balanced"
                ),
            ),
        )
    ]
    for name in ["geneformer", "scgpt"]:
        path = OUT / f"{name}_embeddings.npy"
        if not path.exists():
            raise FileNotFoundError(path)
        source_path = (
            SOURCE_RAW / "geneformer_embeddings.npy"
            if name == "geneformer"
            else SOURCE_RAW / "scgpt_embeddings.npy"
        )
        source_emb = np.load(source_path)
        target_emb = np.load(path)
        models.append(
            (
                name,
                source_emb[source_use],
                target_emb,
                source_y,
                make_pipeline(
                    StandardScaler(),
                    LogisticRegression(
                        C=1.0, max_iter=5000, class_weight="balanced"
                    ),
                ),
            )
        )

    rows, per_group, per_sample, prediction_frames = [], [], [], []
    for name, train_x, test_x, train_y, classifier in models:
        classifier.fit(train_x, train_y)
        test_pred = classifier.predict(test_x)
        rows.append(
            {
                "model": name,
                "evaluation": "source_GSE207817_to_external_Luca",
                **metrics(external_y, test_pred),
            }
        )
        prediction_frames.append(
            pd.DataFrame(
                {
                    "model": name,
                    "evaluation": "external",
                    "group": groups,
                    "true_label": external_y,
                    "predicted_label": test_pred,
                    "correct": external_y == test_pred,
                }
            )
        )
        for group in sorted(np.unique(groups)):
            mask = groups == group
            per_group.append(
                {
                    "model": name,
                    "group": group,
                    **metrics(external_y[mask], test_pred[mask]),
                }
            )
        # Condition-held-out sensitivity within Luca. This is distinct from the
        # leave-one-donor-proxy-out analysis below.
        for held in sorted(np.unique(groups)):
            train = groups != held
            test = groups == held
            local = make_pipeline(
                StandardScaler(),
                LogisticRegression(
                    C=1.0, max_iter=5000, class_weight="balanced"
                ),
            )
            local.fit(test_x[train], external_y[train])
            pred = local.predict(test_x[test])
            per_group.append(
                {
                    "model": name,
                    "group": f"held_out_{held}",
                    **metrics(external_y[test], pred),
                }
            )
        # Leave one uniquely reconciled raw sample out. Unresolved barcode
        # matches are excluded from fitting and testing for this analysis.
        for held in sorted(set(samples) - {"unresolved"}):
            train = (samples != held) & (samples != "unresolved")
            test = samples == held
            local = make_pipeline(
                StandardScaler(),
                LogisticRegression(
                    C=1.0, max_iter=5000, class_weight="balanced"
                ),
            )
            local.fit(test_x[train], external_y[train])
            pred = local.predict(test_x[test])
            per_sample.append(
                {
                    "model": name,
                    "held_out_sample": held,
                    **metrics(external_y[test], pred),
                }
            )
    summary = pd.DataFrame(rows)
    group_summary = pd.DataFrame(per_group)
    sample_summary = pd.DataFrame(per_sample)
    predictions = pd.concat(prediction_frames, ignore_index=True)
    summary.to_csv(EXTERNAL_OUT / "external_transfer_metrics.csv", index=False)
    group_summary.to_csv(
        EXTERNAL_OUT / "external_group_metrics.csv", index=False
    )
    sample_summary.to_csv(
        EXTERNAL_OUT / "external_leave_sample_metrics.csv", index=False
    )
    predictions.to_csv(
        EXTERNAL_OUT / "external_predictions.csv.gz", index=False
    )
    meta = {
        "source": "GSE207817 author-labelled sensory epithelium",
        "target": "Luca/Dabdoub adult human utricle integrated public object",
        "coarse_mapping": {
            "source": "Type I/II HC -> Hair; striolar/extrastriolar SC -> Supporting; hair-cell precursors excluded from training",
            "target": "Type1-HC/Type2-HC -> Hair; SC-1..SC-10, SCLC and ERSC -> Supporting",
        },
        "source_n": int(source_use.sum()),
        "target_n": len(external_y),
        "target_raw_sample_counts": luca_obs["raw_sample"].astype(str).value_counts().to_dict(),
        "hvg_n": len(selected_genes),
        "target_labels_used_for_fitting": False,
        "donor_claim_boundary": (
            "The main external transfer uses no target labels for fitting. "
            "The official supplement, transparent peer-review file and GEO "
            "primary-sample records support one operational donor proxy per "
            "uniquely reconciled specimen. Private patient identifiers are "
            "not public, so the claim is limited to leave-one-donor-proxy-out "
            "within these three specimens. Group-held-out results are "
            "condition-held-out sensitivity."
        ),
        "leave_sample": (
            "Three raw sample accessions (one per condition) were uniquely "
            "reconciled for 5,291 cells. The official metadata audit supports "
            "operational leave-one-donor-proxy-out fits; they exclude the "
            "156 unresolved/multi-sample barcodes and test each held specimen."
        ),
    }
    (EXTERNAL_OUT / "metadata.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )
    print(summary.to_string(index=False))
    print(group_summary.to_string(index=False))
    print(sample_summary.to_string(index=False))


if __name__ == "__main__":
    main()
