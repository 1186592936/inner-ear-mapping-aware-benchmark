"""Paired cell bootstrap for new independent-family predictions."""

from __future__ import annotations

import argparse
import pathlib

import numpy as np
import pandas as pd


ROOT = pathlib.Path(__file__).resolve().parents[2]
FROZEN = ROOT / "work/wp6/raw_reprocessing/gse207817_raw_frozen_predictions.csv.gz"
SCANVI = ROOT / "work/wp6/raw_reprocessing/scanvi/scanvi_predictions.csv.gz"
OBS = ROOT / "work/wp3/gse207817_raw/obs.csv"


def balanced_accuracy(y, pred):
    recalls = []
    for label in np.unique(y):
        mask = y == label
        recalls.append(np.mean(pred[mask] == label))
    return float(np.mean(recalls))


def paired_bootstrap(y, pred_new, pred_old, n_boot, seed):
    rng = np.random.default_rng(seed)
    delta = balanced_accuracy(y, pred_new) - balanced_accuracy(y, pred_old)
    classes = np.unique(y)
    indices = [np.flatnonzero(y == label) for label in classes]
    draws = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        sampled = np.concatenate(
            [rng.choice(index, size=len(index), replace=True) for index in indices]
        )
        draws[b] = balanced_accuracy(
            y[sampled], pred_new[sampled]
        ) - balanced_accuracy(y[sampled], pred_old[sampled])
    return {
        "delta": delta,
        "ci95_low": float(np.quantile(draws, 0.025)),
        "ci95_high": float(np.quantile(draws, 0.975)),
        "p_two_sided": min(
            1.0,
            2 * min(float(np.mean(draws <= 0)), float(np.mean(draws >= 0))),
        ),
        "bootstrap_sd": float(draws.std(ddof=1)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--new-predictions", type=pathlib.Path, required=True)
    parser.add_argument("--new-model", required=True)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=2000)
    args = parser.parse_args()
    new = pd.read_csv(args.new_predictions)
    new = new[new["model"] == args.new_model].copy()
    obs = pd.read_csv(OBS, index_col=0)
    condition = obs["condition"].astype(str)
    frozen = pd.read_csv(FROZEN)
    scanvi = pd.read_csv(SCANVI)
    rows = []
    for scheme in ["stratified5", "leave_one_sample"]:
        n = new[new["scheme"] == scheme][["cell", "true_label", "predicted_label"]]
        for anchor in ["Geneformer_rawUMI", "scGPT_rawUMI", "HVG2000_logistic_trainfold_rawUMI"]:
            a = frozen[
                (frozen["model"] == anchor) & (frozen["scheme"] == scheme)
            ][["cell", "predicted_label"]].rename(
                columns={"predicted_label": "anchor_prediction"}
            )
            paired = n.merge(a, on="cell", validate="one_to_one")
            if len(paired) != 1677:
                raise ValueError(f"Incomplete paired set: {scheme} {anchor} {len(paired)}")
            result = paired_bootstrap(
                paired["true_label"].to_numpy(),
                paired["predicted_label"].to_numpy(),
                paired["anchor_prediction"].to_numpy(),
                args.bootstrap,
                seed=20270102,
            )
            rows.append(
                {
                    "new_model": args.new_model,
                    "anchor": anchor,
                    "scheme": scheme,
                    "train_test": "combined",
                    "n": len(paired),
                    **result,
                }
            )
    mapping = {
        "stratified5": "random_cell_5fold",
        "leave_one_sample": "GroupKFold_8_samples",
        "cross_condition": None,
    }
    for scheme in ["stratified5", "leave_one_sample", "cross_condition"]:
        n = new[new["scheme"] == scheme][["cell", "true_label", "predicted_label"]]
        if scheme == "cross_condition":
            n_scanvi = scanvi[
                (scanvi["model"] == "scanvi_unsupervised_target")
                & (scanvi["scheme"] == scheme)
            ][["train_test", "cell", "predicted_label"]]
            for train_test, group in n_scanvi.groupby("train_test"):
                test_condition = train_test.split("_to_")[1]
                wanted = set(condition.index[condition == test_condition])
                nn = n[n["cell"].isin(wanted)]
                a = group[["cell", "predicted_label"]].rename(
                    columns={"predicted_label": "anchor_prediction"}
                )
                paired = nn.merge(a, on="cell", validate="one_to_one")
                result = paired_bootstrap(
                    paired["true_label"].to_numpy(),
                    paired["predicted_label"].to_numpy(),
                    paired["anchor_prediction"].to_numpy(),
                    args.bootstrap,
                    seed=20270103,
                )
                rows.append(
                    {
                        "new_model": args.new_model,
                        "anchor": "scANVI_unsupervised_target",
                        "scheme": scheme,
                        "train_test": train_test,
                        "n": len(paired),
                        **result,
                    }
                )
        else:
            a = scanvi[
                (scanvi["model"] == "scanvi_unsupervised_target")
                & (scanvi["scheme"] == scheme)
                & (scanvi["train_test"] == mapping[scheme])
            ][["cell", "predicted_label"]].rename(
                columns={"predicted_label": "anchor_prediction"}
            )
            paired = n.merge(a, on="cell", validate="one_to_one")
            result = paired_bootstrap(
                paired["true_label"].to_numpy(),
                paired["predicted_label"].to_numpy(),
                paired["anchor_prediction"].to_numpy(),
                args.bootstrap,
                seed=20270104,
            )
            rows.append(
                {
                    "new_model": args.new_model,
                    "anchor": "scANVI_unsupervised_target",
                    "scheme": scheme,
                    "train_test": mapping[scheme],
                    "n": len(paired),
                    **result,
                }
            )
    result = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    print(result.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
