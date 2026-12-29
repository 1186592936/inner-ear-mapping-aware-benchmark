"""Formal matched-cell and sample-aware scANVI-versus-comparator contrasts."""

from __future__ import annotations

import pathlib
import warnings

import pandas as pd
from sklearn.exceptions import UndefinedMetricWarning

from wp6_conventional_baselines import bh_adjust, paired_bootstrap


ROOT = pathlib.Path(__file__).resolve().parents[2]
BASE = ROOT / "work/wp6/baselines"
WP3 = ROOT / "work/wp3"


def rows_for(pred: pd.DataFrame, model: str, prefix: str) -> pd.DataFrame:
    part = pred[pred["model"].eq(model)].copy()
    part["cell"] = part["cell"].astype(str)
    out = part[
        ["cell", "scheme", "train_test", "true_label", "predicted_label"]
    ].copy()
    out = out.rename(columns={"predicted_label": prefix})
    return out


def main():
    warnings.filterwarnings("ignore", category=UndefinedMetricWarning)
    warnings.filterwarnings("ignore")
    scanvi = pd.read_csv(BASE / "scanvi_predictions.csv.gz")
    if "scanvi_nlayers2_latent30_150_100" not in BASE.joinpath(
        "scanvi_nlayers2_latent30_150_100/scanvi_metadata.json"
    ).read_text(encoding="utf-8"):
        raise RuntimeError("Primary scanVI output is not the long configuration B")

    foundation = pd.read_csv(WP3 / "wp3_utricle_predictions.csv")
    foundation = foundation[foundation["classifier"].eq("logreg_balanced")].copy()
    conventional = pd.read_csv(
        BASE / "conventional_baselines_predictions.csv.gz"
    )
    sample_map = (
        foundation[["cell", "Sample"]]
        .drop_duplicates("cell")
        .assign(cell=lambda x: x["cell"].astype(str))
    )
    scanvi = scanvi.merge(sample_map, on="cell", how="left", validate="many_to_one")
    if scanvi["Sample"].isna().any():
        raise ValueError("Some scANVI prediction cells lack biological sample IDs")

    comparisons = []
    for model, prefix, source in [
        ("Geneformer_V2_104M", "foundation", foundation),
        ("scGPT_whole_human", "foundation", foundation),
        ("hvg2000_logreg", "baseline", conventional),
        ("pca50_hvg2000_logreg", "baseline", conventional),
        ("hvg2000_knn5_cosine", "baseline", conventional),
        ("marker_score_nearest_centroid", "baseline", conventional),
    ]:
        part = rows_for(source, model, prefix)
        comparisons.append((model, prefix, part))

    output = []
    for comparator, family, other in comparisons:
        for scheme in ["stratified5", "leave_one_sample", "cross_condition"]:
            directions = (
                ["all"] if scheme != "cross_condition" else ["od_to_vs", "vs_to_od"]
            )
            for direction in directions:
                current = scanvi[
                    scanvi["scheme"].eq(scheme)
                    & (scanvi["train_test"].eq(direction) if direction != "all" else True)
                ][["cell", "Sample", "true_label", "predicted_label"]]
                candidate = other[
                    other["scheme"].eq(scheme)
                    & (other["train_test"].eq(direction) if direction != "all" else True)
                ][["cell", family]]
                merged = current.merge(
                    candidate, on="cell", validate="one_to_one"
                )
                # The contrast is scANVI minus the specified comparator.
                stat = paired_bootstrap(
                    merged["true_label"].to_numpy(),
                    merged["predicted_label"].to_numpy(),
                    merged[family].to_numpy(),
                    merged["Sample"].to_numpy(),
                    scheme,
                    seed=0,
                )
                output.append(
                    {
                        "comparison": f"scANVI_B_minus_{comparator}",
                        "comparator_family": family,
                        "comparator": comparator,
                        "scheme": scheme,
                        "direction": direction,
                        "n_cells": len(merged),
                        **stat,
                    }
                )
    result = pd.DataFrame(output)
    result = result.rename(
        columns={
            "delta_foundation_minus_baseline": "delta_scanvi_minus_comparator"
        }
    )
    result["q_value_bh"] = bh_adjust(result["bootstrap_p_two_sided"])
    path = BASE / "scanvi_vs_comparators_paired_bootstrap.csv"
    result.to_csv(path, index=False)
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
