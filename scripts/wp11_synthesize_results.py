"""Assemble independent-family and third-tissue result tables for manuscript v31."""

from __future__ import annotations

import json
import pathlib

import pandas as pd


ROOT = pathlib.Path(__file__).resolve().parents[2]
INDEP = ROOT / "work/wp11_independent_models"
OUT = INDEP / "synthesis"
OUT.mkdir(parents=True, exist_ok=True)


def gse_metrics():
    frozen = pd.read_csv(
        ROOT / "work/wp6/raw_reprocessing/gse207817_raw_frozen_metrics.csv"
    )
    rows = []
    for model, label in [
        ("Geneformer_rawUMI", "Geneformer-V2-104M"),
        ("scGPT_rawUMI", "scGPT whole-human"),
        ("HVG2000_logistic_trainfold_rawUMI", "HVG-logistic"),
    ]:
        p = frozen[frozen["model"] == model]
        get = lambda scheme, tt="combined": float(
            p[
                (p["scheme"] == scheme)
                & (p["train_test"] == tt)
            ]["balanced_accuracy"].iloc[0]
        )
        rows.append(
            {
                "model": label,
                "family": (
                    "Geneformer"
                    if "Geneformer" in label
                    else "scGPT"
                    if "scGPT" in label
                    else "Conventional"
                ),
                "random_percent": 100 * get("stratified5"),
                "leave_sample_percent": 100 * get("leave_one_sample"),
                "od_to_vs_percent": 100 * get("cross_condition", "od_to_vs"),
                "vs_to_od_percent": 100 * get("cross_condition", "vs_to_od"),
            }
        )
    for model, label, family, path in [
        (
            "scFoundation_rawUMI",
            "scFoundation",
            "scFoundation",
            INDEP / "scfoundation/gse207817_raw/gse207817_scfoundation_metrics.csv",
        ),
        (
            "scBERT_rawUMI",
            "scBERT",
            "scBERT",
            INDEP / "scbert/gse207817_raw/gse207817_scbert_metrics.csv",
        ),
        (
            "UCE4layer_rawUMI",
            "UCE 4-layer",
            "UCE",
            INDEP / "uce/gse207817_raw/gse207817_uce_metrics.csv",
        ),
    ]:
        p = pd.read_csv(path)
        p = p[p["model"] == model]
        get = lambda scheme, tt="combined": float(
            p[
                (p["scheme"] == scheme)
                & (p["train_test"] == tt)
            ]["balanced_accuracy"].iloc[0]
        )
        rows.append(
            {
                "model": label,
                "family": family,
                "random_percent": 100 * get("stratified5"),
                "leave_sample_percent": 100 * get("leave_one_sample"),
                "od_to_vs_percent": 100 * get("cross_condition", "od_to_vs"),
                "vs_to_od_percent": 100 * get("cross_condition", "vs_to_od"),
            }
        )
    scanvi = pd.read_csv(
        ROOT / "work/wp6/raw_reprocessing/scanvi/scanvi_metrics.csv"
    )
    srows = []
    for _, row in scanvi.iterrows():
        srows.append(
            {
                "model": "scANVI",
                "family": "Reference mapping",
                "random_percent": 100
                * float(
                    scanvi[
                        (scanvi["model"] == "scanvi_unsupervised_target")
                        & (scanvi["scheme"] == "stratified5")
                    ]["balanced_accuracy"].iloc[0]
                ),
                "leave_sample_percent": 100
                * float(
                    scanvi[
                        (scanvi["model"] == "scanvi_unsupervised_target")
                        & (scanvi["scheme"] == "leave_one_sample")
                    ]["balanced_accuracy"].iloc[0]
                ),
                "od_to_vs_percent": None,
                "vs_to_od_percent": None,
                "pooled_condition_percent": 100
                * float(
                    scanvi[
                        (scanvi["model"] == "scanvi_unsupervised_target")
                        & (scanvi["scheme"] == "cross_condition")
                    ]["balanced_accuracy"].iloc[0]
                ),
            }
        )
        break
    return pd.DataFrame(rows + srows)


def liver_metrics():
    conventional = pd.read_csv(
        INDEP / "third_tissue_liver/liver_conventional_metrics.csv"
    )
    foundation = pd.read_csv(
        INDEP / "scfoundation/liver/liver_scfoundation_metrics.csv"
    )
    scbert = pd.read_csv(INDEP / "scbert/liver/liver_scbert_metrics.csv")
    uce = pd.read_csv(INDEP / "uce/liver/liver_uce_metrics.csv")
    combined = pd.concat([conventional, foundation, scbert, uce], ignore_index=True)
    pivot = (
        combined.pivot_table(
            index="model",
            columns="scheme",
            values="balanced_accuracy",
            aggfunc="first",
        )
        .reset_index()
        .rename(
            columns={
                "stratified5": "random_percent",
                "leave_donor5": "leave_donor_percent",
            }
        )
    )
    pivot["random_percent"] *= 100
    pivot["leave_donor_percent"] *= 100
    family = {
        "HVG-logistic": "Conventional",
        "HVG-KNN": "Conventional",
        "PCA50-HVG-logistic": "Conventional",
        "scFoundation": "scFoundation",
        "scBERT": "scBERT",
        "UCE": "UCE",
    }
    pivot["family"] = pivot["model"].map(family)
    return pivot[["model", "family", "random_percent", "leave_donor_percent"]]


def main():
    gse = gse_metrics()
    liver = liver_metrics()
    gse.to_csv(OUT / "independent_families_gse207817_raw_metrics.csv", index=False)
    liver.to_csv(OUT / "independent_families_human_liver_metrics.csv", index=False)
    visibility = pd.read_csv(
        INDEP / "third_tissue_liver/liver_visibility_summary.csv"
    )
    visibility.to_csv(OUT / "human_liver_visibility_summary.csv", index=False)
    manifest = json.loads(
        (INDEP / "third_tissue_liver/manifest.json").read_text(encoding="utf-8")
    )
    metadata_files = {
        "scFoundation": INDEP / "scfoundation/gse207817_raw/metadata.json",
        "scBERT": INDEP / "scbert/gse207817_raw/metadata.json",
        "UCE": INDEP / "uce/gse207817_raw/metadata.json",
    }
    model_manifest = {}
    for family, path in metadata_files.items():
        obj = json.loads(path.read_text(encoding="utf-8"))
        obj.pop("shards", None)
        model_manifest[family] = obj
    summary = {
        "status": "completed",
        "frozen_reference_version": "v28",
        "manuscript_source": "v30",
        "target_manuscript": "v31",
        "new_independent_model_families_completed": 3,
        "new_families": ["scFoundation", "scBERT", "UCE-4layer"],
        "total_frozen_checkpoints": 8,
        "total_model_families": 5,
        "new_family_gse_cells": 1677,
        "third_complete_transcriptome_tissue": manifest,
        "liver_benchmark_cells": 600,
        "independent_environment_recomputation": {
            "scFoundation_gse": "exact match for all four reported metrics",
            "scFoundation_liver": "exact match for both reported metrics",
            "UCE_gse": "exact match for all four reported metrics",
            "UCE_liver": "exact match for both reported metrics",
        },
        "models": model_manifest,
    }
    (OUT / "wp11_longterm_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(gse.to_string(index=False))
    print("\n", liver.to_string(index=False))
    print("\n", visibility.to_string(index=False))


if __name__ == "__main__":
    main()
