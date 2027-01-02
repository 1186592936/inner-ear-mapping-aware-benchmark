"""Evaluate new independent-family embeddings on HIEDRA and Luca."""

from __future__ import annotations

import argparse
import pathlib

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = pathlib.Path(__file__).resolve().parents[2]
SOURCE_OBS = ROOT / "work/wp3/gse207817_raw/obs.csv"


def classifier():
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(C=1.0, max_iter=5000, class_weight="balanced"),
    )


def metrics(y, pred):
    recalls = recall_score(
        y, pred, labels=["Hair", "Supporting"], average=None, zero_division=0
    )
    return {
        "n": int(len(y)),
        "accuracy": accuracy_score(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "macro_f1": f1_score(y, pred, average="macro"),
        "hair_recall": recalls[0],
        "supporting_recall": recalls[1],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--source-embeddings", type=pathlib.Path, required=True)
    parser.add_argument("--target", choices=["hiedra", "luca"], required=True)
    parser.add_argument("--target-embeddings", type=pathlib.Path, required=True)
    parser.add_argument("--output-dir", type=pathlib.Path, required=True)
    args = parser.parse_args()
    source_obs = pd.read_csv(SOURCE_OBS, index_col=0)
    source_use = source_obs["cell_type"].astype(str).ne("Hair cell precursors").to_numpy()
    source_y = np.where(
        source_obs["cell_type"].astype(str).str.contains("HC").to_numpy(),
        "Hair",
        "Supporting",
    )
    source_x = np.load(args.source_embeddings)
    target_x = np.load(args.target_embeddings)
    if len(source_x) != len(source_obs):
        raise ValueError("Source embeddings do not match source metadata")
    model = classifier()
    model.fit(source_x[source_use], source_y[source_use])
    target_dir = (
        ROOT / "work/wp3/hiedra_external"
        if args.target == "hiedra"
        else ROOT / "work/wp3/luca_external_raw"
    )
    target_obs = pd.read_csv(target_dir / "obs.csv", index_col=0)
    if len(target_x) != len(target_obs):
        raise ValueError("Target embeddings do not match metadata")
    target_y = target_obs["coarse_label"].astype(str).to_numpy()
    pred = model.predict(target_x)
    rows = [
        {
            "model": args.model_name,
            "target": args.target,
            "evaluation": f"source_GSE207817_to_{args.target}",
            **metrics(target_y, pred),
        }
    ]
    pred_frame = pd.DataFrame(
        {
            "model": args.model_name,
            "target": args.target,
            "cell": target_obs.index.astype(str),
            "true_label": target_y,
            "predicted_label": pred,
            "correct": target_y == pred,
        }
    )
    group_rows = []
    if args.target == "hiedra":
        groups = target_obs["Fetal_Age"].astype(str).to_numpy()
        for group in sorted(np.unique(groups)):
            mask = groups == group
            group_rows.append(
                {
                    "model": args.model_name,
                    "target": args.target,
                    "group_type": "fetal_age",
                    "group": group,
                    **metrics(target_y[mask], pred[mask]),
                }
            )
        for held in sorted(np.unique(groups)):
            train, test = groups != held, groups == held
            local = classifier()
            local.fit(target_x[train], target_y[train])
            local_pred = local.predict(target_x[test])
            group_rows.append(
                {
                    "model": args.model_name,
                    "target": args.target,
                    "group_type": "held_age_target_fit",
                    "group": held,
                    **metrics(target_y[test], local_pred),
                }
            )
        local_rows = []
    else:
        groups = target_obs["raw_sample"].astype(str).to_numpy()
        for group in sorted(np.unique(groups)):
            mask = groups == group
            group_rows.append(
                {
                    "model": args.model_name,
                    "target": args.target,
                    "group_type": "condition_sample",
                    "group": group,
                    **metrics(target_y[mask], pred[mask]),
                }
            )
        registry = pd.read_csv(
            ROOT
            / "work/wp6/statistics/luca_donor_proxy/donor_proxy_cluster_registry.csv"
        )
        lookup = registry.set_index("raw_sample")["donor_proxy_id"].to_dict()
        donors = np.asarray([lookup[group] for group in groups])
        local_rows = []
        for held in sorted(np.unique(donors)):
            train, test = donors != held, donors == held
            local = classifier()
            local.fit(target_x[train], target_y[train])
            local_pred = local.predict(target_x[test])
            local_rows.append(
                {
                    "model": args.model_name,
                    "target": args.target,
                    "evaluation": "leave_one_donor_proxy_out_target_fit",
                    "held_out": held,
                    "raw_sample": groups[test][0],
                    **metrics(target_y[test], local_pred),
                }
            )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output_dir / "transfer_metrics.csv", index=False)
    pd.DataFrame(group_rows).to_csv(args.output_dir / "group_metrics.csv", index=False)
    pred_frame.to_csv(args.output_dir / "predictions.csv.gz", index=False)
    if args.target == "luca":
        local_frame = pd.DataFrame(local_rows)
        local_frame.to_csv(
            args.output_dir / "leave_one_donor_proxy_out_per_donor.csv",
            index=False,
        )
        summary = {
            "model": args.model_name,
            "target": args.target,
            "n_donor_proxies": len(local_frame),
            "donor_macro_balanced_accuracy": local_frame[
                "balanced_accuracy"
            ].mean(),
            "donor_ba_sd": local_frame["balanced_accuracy"].std(ddof=1),
            "donor_ba_min": local_frame["balanced_accuracy"].min(),
            "donor_ba_max": local_frame["balanced_accuracy"].max(),
        }
        pd.DataFrame([summary]).to_csv(
            args.output_dir / "leave_one_donor_proxy_out_summary.csv", index=False
        )
        print(pd.DataFrame([summary]).to_string(index=False))
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
