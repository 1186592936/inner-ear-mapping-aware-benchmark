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
OUT = WP3 / "hiedra_external"
EXTERNAL_OUT = ROOT / "work/wp6/external_hiedra"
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
    source_x = sp.load_npz(WP3 / "utricle_subset_counts.npz").tocsr()
    source_obs = pd.read_csv(WP3 / "utricle_subset_obs.csv", index_col=0)
    source_var = pd.read_csv(WP3 / "utricle_subset_var.csv", index_col=0)
    source_symbols = source_var["gene_symbol"].astype(str).to_numpy()
    use = source_obs["cell_type"].astype(str).ne("Hair cell precursors").to_numpy()
    source_y = np.where(
        source_obs["cell_type"].astype(str).str.contains("HC").to_numpy(),
        "Hair",
        "Supporting",
    )
    counts = sp.load_npz(OUT / "counts_countlike.npz").tocsr().astype(np.float64)
    totals = np.asarray(counts.sum(axis=1)).ravel()
    inv = np.divide(
        10000.0,
        totals,
        out=np.zeros_like(totals),
        where=totals > 0,
    )
    normalized = sp.diags(inv) @ counts
    normalized.data = np.log1p(normalized.data)
    hiedra_var = pd.read_csv(OUT / "var.csv", index_col=0)
    hiedra_symbols = hiedra_var["gene_symbol"].astype(str).to_numpy()
    hiedra_symbol_to_idx = {}
    for index, symbol in enumerate(hiedra_symbols):
        hiedra_symbol_to_idx.setdefault(symbol, index)
    source_candidates = sorted(set(source_symbols) & set(hiedra_symbol_to_idx))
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
    xe = normalized[:, [hiedra_symbol_to_idx[x] for x in selected]].toarray()
    return xs, xe, source_y[use], selected


def main():
    source_obs = pd.read_csv(WP3 / "utricle_subset_obs.csv", index_col=0)
    source_obs["coarse_label"] = np.where(
        source_obs["cell_type"].astype(str).str.contains("HC"),
        "Hair",
        "Supporting",
    )
    source_use = source_obs["cell_type"].astype(str).ne(
        "Hair cell precursors"
    ).to_numpy()
    source_y = source_obs.loc[source_use, "coarse_label"].to_numpy()
    hiedra_obs = pd.read_csv(OUT / "obs.csv", index_col=0)
    external_y = hiedra_obs["coarse_label"].astype(str).to_numpy()
    groups = hiedra_obs["Fetal_Age"].astype(str).to_numpy()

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
            WP3 / "utricle_geneformer_v2_104m_embeddings.npy"
            if name == "geneformer"
            else WP3 / "utricle_scgpt_whole_human_embeddings.npy"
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

    rows, per_group, prediction_frames = [], [], []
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
        # Held-fetal-age sensitivity within HIEDRA.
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
    summary = pd.DataFrame(rows)
    group_summary = pd.DataFrame(per_group)
    predictions = pd.concat(prediction_frames, ignore_index=True)
    summary.to_csv(EXTERNAL_OUT / "external_transfer_metrics.csv", index=False)
    group_summary.to_csv(
        EXTERNAL_OUT / "external_group_metrics.csv", index=False
    )
    predictions.to_csv(
        EXTERNAL_OUT / "external_predictions.csv.gz", index=False
    )
    meta = {
        "source": "GSE207817 author-labelled sensory epithelium",
        "target": "HIEDRA author-labelled fetal vestibular hair and supporting subset",
        "coarse_mapping": {
            "source": "Type I/II HC -> Hair; striolar/extrastriolar SC -> Supporting; hair-cell precursors excluded from training",
            "target": "Vestibular hair cells -> Hair; vestibular otolith and ampulla supporting cells -> Supporting",
        },
        "source_n": int(source_use.sum()),
        "target_n": len(external_y),
        "target_fetal_age_counts": hiedra_obs["Fetal_Age"].astype(str).value_counts().to_dict(),
        "hvg_n": len(selected_genes),
        "target_labels_used_for_fitting": False,
        "hierarchy_note": (
            "HIEDRA obs exposes Fetal_Age but the replicate field is a cell "
            "identifier, not a donor ID. Main external transfer uses no target "
            "labels; held-age results are sensitivity analyses only."
        ),
    }
    (EXTERNAL_OUT / "metadata.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )
    print(summary.to_string(index=False))
    print(group_summary.to_string(index=False))


if __name__ == "__main__":
    main()
