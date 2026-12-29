"""Label-permutation and class-balance controls for adult Luca external transfer."""

from __future__ import annotations

import json
import pathlib

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score


ROOT = pathlib.Path(__file__).resolve().parents[2]
DATA = ROOT / "work/wp6/external_luca"
OUT = ROOT / "work/wp6/statistics"
OUT.mkdir(parents=True, exist_ok=True)


def main():
    forward = pd.read_csv(DATA / "external_predictions.csv.gz")
    forward = forward[forward["evaluation"].eq("external")].copy()
    scanvi = pd.read_csv(DATA / "external_scanvi_predictions.csv.gz")
    scanvi["model"] = "scANVI_B"
    scanvi["evaluation"] = "external"
    pred = pd.concat([forward, scanvi], ignore_index=True)

    rows = []
    rng = np.random.default_rng(20261226)
    for model, part in pred.groupby("model"):
        part = part.reset_index(drop=True)
        truth = part["true_label"].to_numpy()
        predicted = part["predicted_label"].to_numpy()
        groups = part["group"].astype(str).to_numpy()
        observed = balanced_accuracy_score(truth, predicted)
        null = []
        positions = [np.flatnonzero(groups == group) for group in sorted(set(groups))]
        for _ in range(5000):
            permuted = truth.copy()
            for index in positions:
                permuted[index] = rng.permutation(permuted[index])
            null.append(balanced_accuracy_score(permuted, predicted))
        null = np.asarray(null)
        rows.append(
            {
                "model": model,
                "control": "within_condition_label_permutation",
                "n": len(part),
                "observed_balanced_accuracy": observed,
                "null_mean": null.mean(),
                "null_sd": null.std(ddof=1),
                "null_lo95": np.quantile(null, 0.025),
                "null_hi95": np.quantile(null, 0.975),
                "permutation_p_ge_observed": float(
                    (1 + np.sum(null >= observed)) / (len(null) + 1)
                ),
                "n_permutations": len(null),
            }
        )

        # Equalize Hair/Supporting counts within every external condition,
        # preserving the smallest observed class count per stratum. Evaluate
        # the frozen predictions without refitting.
        balanced_indices = []
        for group in sorted(set(groups)):
            idx = np.flatnonzero(groups == group)
            ids_hair = idx[truth[idx] == "Hair"]
            ids_supporting = idx[truth[idx] == "Supporting"]
            size = min(len(ids_hair), len(ids_supporting))
            balanced_indices.extend(rng.choice(ids_hair, size, replace=False))
            balanced_indices.extend(rng.choice(ids_supporting, size, replace=False))
        balanced_indices = np.asarray(balanced_indices)
        balanced_values = []
        for _ in range(2000):
            sampled = []
            for group in sorted(set(groups)):
                group_idx = balanced_indices[groups[balanced_indices] == group]
                sampled.extend(
                    rng.choice(group_idx, len(group_idx), replace=True).tolist()
                )
            sampled = np.asarray(sampled)
            balanced_values.append(
                balanced_accuracy_score(truth[sampled], predicted[sampled])
            )
        rows.append(
            {
                "model": model,
                "control": "within_group_class_balanced",
                "n": len(balanced_indices),
                "observed_balanced_accuracy": float(
                    balanced_accuracy_score(
                        truth[balanced_indices], predicted[balanced_indices]
                    )
                ),
                "null_mean": np.mean(balanced_values),
                "null_sd": np.std(balanced_values, ddof=1),
                "null_lo95": np.quantile(balanced_values, 0.025),
                "null_hi95": np.quantile(balanced_values, 0.975),
                "permutation_p_ge_observed": np.nan,
                "n_permutations": len(balanced_values),
            }
        )
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "external_confounding_and_permutation_controls.csv", index=False)
    meta = {
        "label_permutation": (
            "5000 permutations of true Hair/Supporting labels within Time0, "
            "Control and Treated; fixed source-trained predictions"
        ),
        "class_balance": (
            "Within each condition subsample Supporting to the observed Hair "
            "count, yielding equal Hair/Supporting numbers per condition; "
            "2000 resamples evaluate frozen predictions without refitting"
        ),
    }
    (OUT / "external_confounding_controls_metadata.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
