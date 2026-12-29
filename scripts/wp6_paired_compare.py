"""Recompute foundation-versus-baseline paired bootstrap on matched cells."""

from __future__ import annotations

import pathlib
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import UndefinedMetricWarning

from wp6_conventional_baselines import OUT, WP3, bh_adjust, paired_bootstrap


def main():
    warnings.filterwarnings("ignore", category=UndefinedMetricWarning)
    warnings.filterwarnings("ignore")
    foundation = pd.read_csv(WP3 / "wp3_utricle_predictions.csv")
    foundation = foundation[foundation.classifier == "logreg_balanced"].copy()
    baseline = pd.read_csv(OUT / "conventional_baselines_predictions.csv.gz")
    rows = []
    for fm in ["Geneformer_V2_104M", "scGPT_whole_human"]:
        for bm in sorted(baseline.model.unique()):
            for scheme in ["stratified5", "leave_one_sample", "cross_condition"]:
                fp = foundation[(foundation.model == fm) & (foundation.scheme == scheme)]
                bp = baseline[(baseline.model == bm) & (baseline.scheme == scheme)]
                directions = ["all"] if scheme != "cross_condition" else ["od_to_vs", "vs_to_od"]
                for direction in directions:
                    fpart = fp if direction == "all" else fp[fp.train_test == direction]
                    bpart = bp if direction == "all" else bp[bp.train_test == direction]
                    cols_f = ["cell", "Sample", "true_label", "predicted_label"]
                    cols_b = ["cell", "predicted_label"]
                    merged = fpart[cols_f].merge(
                        bpart[cols_b],
                        on="cell",
                        suffixes=("_foundation", "_baseline"),
                        validate="one_to_one",
                    )
                    stat = paired_bootstrap(
                        merged.true_label.to_numpy(),
                        merged.predicted_label_foundation.to_numpy(),
                        merged.predicted_label_baseline.to_numpy(),
                        merged["Sample"].to_numpy(),
                        scheme,
                        seed=0,
                    )
                    rows.append(
                        {
                            "foundation_model": fm,
                            "baseline": bm,
                            "scheme": scheme,
                            "direction": direction,
                            "n_cells": len(merged),
                            **stat,
                        }
                    )
    out = pd.DataFrame(rows)
    out["q_value_bh"] = bh_adjust(out.bootstrap_p_two_sided)
    out.to_csv(OUT / "foundation_vs_baseline_paired_bootstrap.csv", index=False)
    print(
        out[
            [
                "foundation_model",
                "baseline",
                "scheme",
                "direction",
                "delta_foundation_minus_baseline",
                "delta_lo95",
                "delta_hi95",
                "q_value_bh",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
