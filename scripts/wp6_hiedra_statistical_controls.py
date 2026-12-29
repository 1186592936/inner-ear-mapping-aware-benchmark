"""Paired, age-weighted, permutation and class-balance controls for HIEDRA."""

from __future__ import annotations

import itertools
import json
import pathlib
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import UndefinedMetricWarning
from sklearn.metrics import balanced_accuracy_score

from wp6_conventional_baselines import paired_bootstrap


ROOT = pathlib.Path(__file__).resolve().parents[2]
DATA = ROOT / "work/wp6/external_hiedra"
OUT = ROOT / "work/wp6/statistics"
OUT.mkdir(parents=True, exist_ok=True)


def main():
    warnings.filterwarnings("ignore", category=UndefinedMetricWarning)
    warnings.filterwarnings("ignore")
    obs = pd.read_csv(ROOT / "work/wp3/hiedra_external/obs.csv", index_col=0)
    cells = obs.index.astype(str).to_numpy()
    forward = pd.read_csv(DATA / "external_predictions.csv.gz")
    forward = forward[forward["evaluation"].eq("external")].copy()
    frames = []
    for model, part in forward.groupby("model", sort=False):
        part = part.reset_index(drop=True)
        if len(part) != len(cells):
            raise ValueError(model)
        part["cell"] = cells
        frames.append(part)
    scanvi = pd.read_csv(DATA / "external_scanvi_predictions.csv.gz")
    scanvi["model"] = "scANVI_B"
    scanvi["evaluation"] = "external"
    scanvi["group"] = scanvi["Fetal_Age"].astype(str)
    frames.append(scanvi)
    pred = pd.concat(frames, ignore_index=True)

    pair_rows = []
    models = sorted(pred["model"].unique())
    for a, b in itertools.combinations(models, 2):
        aa = pred[pred["model"].eq(a)].set_index("cell")
        bb = pred[pred["model"].eq(b)].set_index("cell")
        common = aa.index.intersection(bb.index)
        aa, bb = aa.loc[common], bb.loc[common]
        if not aa["true_label"].equals(bb["true_label"]):
            raise ValueError(f"Label mismatch {a}/{b}")
        stat = paired_bootstrap(
            aa["true_label"].to_numpy(),
            aa["predicted_label"].to_numpy(),
            bb["predicted_label"].to_numpy(),
            aa["group"].astype(str).to_numpy(),
            "leave_one_sample",
            n_boot=5000,
            seed=20261226,
        )
        pair_rows.append(
            {
                "model_a": a,
                "model_b": b,
                "n": len(common),
                "delta_a_minus_b": stat["delta_foundation_minus_baseline"],
                "lo95": stat["delta_lo95"],
                "hi95": stat["delta_hi95"],
                "p_two_sided": stat["bootstrap_p_two_sided"],
                "bootstrap_unit": stat["bootstrap_unit"],
            }
        )
    pd.DataFrame(pair_rows).to_csv(
        OUT / "hiedra_paired_age_cluster_bootstrap.csv", index=False
    )

    age_rows, perm_rows = [], []
    rng = np.random.default_rng(20261226)
    for model, part in pred.groupby("model"):
        part = part.set_index("cell")
        truth = part["true_label"].astype(str).to_numpy()
        predicted = part["predicted_label"].astype(str).to_numpy()
        groups = part["group"].astype(str).to_numpy()
        observed = balanced_accuracy_score(truth, predicted)
        per_age = [
            balanced_accuracy_score(truth[groups == g], predicted[groups == g])
            for g in sorted(set(groups))
        ]
        age_rows.append(
            {
                "model": model,
                "n": len(part),
                "overall_balanced_accuracy": observed,
                "age_equal_weight_mean_balanced_accuracy": np.mean(per_age),
                "age_sd": np.std(per_age, ddof=1),
                "age_min": np.min(per_age),
                "age_max": np.max(per_age),
            }
        )
        positions = [np.flatnonzero(groups == g) for g in sorted(set(groups))]
        null = []
        for _ in range(5000):
            permuted = truth.copy()
            for index in positions:
                permuted[index] = rng.permutation(permuted[index])
            null.append(balanced_accuracy_score(permuted, predicted))
        perm_rows.append(
            {
                "model": model,
                "observed": observed,
                "null_mean": np.mean(null),
                "null_sd": np.std(null, ddof=1),
                "p_ge_observed": (1 + np.sum(np.asarray(null) >= observed)) / 5001,
                "n_permutations": 5000,
            }
        )
        # Equal Hair/Supporting counts within every fetal age, evaluated using
        # fixed predictions without refitting.
        balanced_idx = []
        for index in positions:
            hair = index[truth[index] == "Hair"]
            support = index[truth[index] == "Supporting"]
            size = min(len(hair), len(support))
            balanced_idx.extend(rng.choice(hair, size, replace=False))
            balanced_idx.extend(rng.choice(support, size, replace=False))
        balanced_idx = np.asarray(balanced_idx)
        age_rows[-1]["within_age_class_balanced_n"] = len(balanced_idx)
        age_rows[-1]["within_age_class_balanced_ba"] = (
            balanced_accuracy_score(truth[balanced_idx], predicted[balanced_idx])
            if len(balanced_idx)
            else np.nan
        )
    pd.DataFrame(age_rows).to_csv(OUT / "hiedra_age_weighted_metrics.csv", index=False)
    pd.DataFrame(perm_rows).to_csv(OUT / "hiedra_age_stratified_permutation.csv", index=False)
    print(pd.DataFrame(pair_rows).to_string(index=False))
    print(pd.DataFrame(age_rows).to_string(index=False))
    print(pd.DataFrame(perm_rows).to_string(index=False))


if __name__ == "__main__":
    main()
