"""Exact sample-level paired sign-flip tests for model and baseline comparisons."""

from __future__ import annotations

import itertools
import json
import pathlib
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score
from statsmodels.stats.multitest import multipletests


ROOT = pathlib.Path(__file__).resolve().parents[2]
WP3 = ROOT / "work/wp3"
BASE = ROOT / "work/wp6/baselines"
OUT = ROOT / "work/wp6/statistics"
OUT.mkdir(parents=True, exist_ok=True)


def exact_signflip(diffs):
    diffs = np.asarray(diffs, float)
    obs = abs(diffs.mean())
    n = len(diffs)
    ge = 0
    for signs in itertools.product([-1, 1], repeat=n):
        val = abs((diffs * np.asarray(signs)).mean())
        if val >= obs - 1e-15:
            ge += 1
    return ge / (2**n)


def compare(pred, model_a, model_b, scheme):
    a = pred[
        (pred.model == model_a)
        & (pred.scheme == scheme)
        & (pred.classifier == "logreg_balanced")
    ]
    if len(a) == 0 and scheme == "cross_condition":
        # Predictions of frozen foundation models use direction labels under train_test.
        a = pred[(pred.model == model_a) & (pred.scheme == scheme) & (pred.classifier == "logreg_balanced")]
    b = pred[(pred.model == model_b) & (pred.scheme == scheme)]
    if len(b) == 0:
        return None
    rows = []
    directions = ["all"] if scheme != "cross_condition" else sorted(a.train_test.unique())
    for direction in directions:
        aa = a if direction == "all" else a[a.train_test == direction]
        bb = b if direction == "all" else b[b.train_test == direction]
        merged = aa[["cell", "Sample", "true_label", "predicted_label"]].merge(
            bb[["cell", "predicted_label"]],
            on="cell",
            suffixes=("_a", "_b"),
            validate="one_to_one",
        )
        diffs, samples = [], []
        for sample, part in merged.groupby("Sample"):
            y = part.true_label.to_numpy()
            ba_a = balanced_accuracy_score(y, part.predicted_label_a)
            ba_b = balanced_accuracy_score(y, part.predicted_label_b)
            diffs.append(ba_a - ba_b)
            samples.append(sample)
        rows.append(
            {
                "model_a": model_a,
                "model_b": model_b,
                "scheme": scheme,
                "direction": direction,
                "n_samples": len(diffs),
                "mean_sample_balanced_accuracy_difference": float(np.mean(diffs)),
                "min_sample_difference": float(np.min(diffs)),
                "max_sample_difference": float(np.max(diffs)),
                "exact_paired_signflip_p": exact_signflip(diffs),
                "sample_differences": json.dumps(
                    {s: float(d) for s, d in zip(samples, diffs)}
                ),
            }
        )
    return rows


def main():
    warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")
    f_pred = pd.read_csv(WP3 / "wp3_utricle_predictions.csv")
    f_pred = f_pred[f_pred.classifier == "logreg_balanced"]
    b_pred = pd.read_csv(BASE / "conventional_baselines_predictions.csv.gz")
    obs = pd.read_csv(WP3 / "utricle_subset_obs.csv", index_col=0)
    sample_map = obs["Sample"].astype(str).to_dict()
    b_pred["Sample"] = b_pred["cell"].astype(str).map(sample_map)
    # Conventional marker/score methods have no logistic classifier column, so align schema.
    b_pred["classifier"] = "logreg_balanced"
    s_pred = pd.read_csv(BASE / "scanvi_predictions.csv.gz")
    s_pred["Sample"] = s_pred["cell"].astype(str).map(sample_map)
    s_pred["classifier"] = "logreg_balanced"
    scanvi_model = "scanvi_B_nlayers2_latent30_150_100"
    s_pred["model"] = scanvi_model
    all_pred = pd.concat([f_pred, b_pred, s_pred], ignore_index=True)
    rows = []
    for scheme in ["stratified5", "leave_one_sample", "cross_condition"]:
        for a, b in [
            ("Geneformer_V2_104M", "scGPT_whole_human")
        ]:
            r = compare(all_pred, a, b, scheme)
            if r:
                rows.extend(r)
        for fm in ["Geneformer_V2_104M", "scGPT_whole_human"]:
            for baseline in sorted(b_pred.model.unique()):
                r = compare(all_pred, fm, baseline, scheme)
                if r:
                    rows.extend(r)
                # compare function expects baseline classifier filter only for a; b works
        for comparator in [
            "Geneformer_V2_104M",
            "scGPT_whole_human",
            *sorted(b_pred.model.unique()),
        ]:
            r = compare(all_pred, scanvi_model, comparator, scheme)
            if r:
                rows.extend(r)
    out = pd.DataFrame(rows)
    out["q_value_bh"] = np.nan
    mask = out.exact_paired_signflip_p.notna()
    out.loc[mask, "q_value_bh"] = multipletests(
        out.loc[mask, "exact_paired_signflip_p"], method="fdr_bh"
    )[1]
    out.to_csv(OUT / "sample_level_exact_signflip_tests.csv", index=False)
    meta = {
        "unit": "sample",
        "test": "two-sided paired sign-flip permutation over all 2^n sign assignments",
        "metric": "per-sample balanced accuracy difference",
        "multiplicity": "Benjamini-Hochberg FDR over recorded model-comparison rows",
        "caveat": "Eight or fewer biological samples; exact p values have low resolution and are descriptive, not sole evidence.",
    }
    (OUT / "sample_level_permutation_metadata.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )
    print(out[["model_a","model_b","scheme","direction","n_samples","mean_sample_balanced_accuracy_difference","exact_paired_signflip_p","q_value_bh"]].to_string(index=False))


if __name__ == "__main__":
    main()
