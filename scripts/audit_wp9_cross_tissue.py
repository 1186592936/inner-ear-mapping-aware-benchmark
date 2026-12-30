"""Integrity audit for the frozen cross-tissue datasets and computed outputs."""

from __future__ import annotations

import hashlib
import json
import pathlib

import anndata as ad
import numpy as np
import pandas as pd


ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "work/wp9_cross_tissue"
DATA = ROOT / "work/data/external_cross_organ"
AUDIT = ROOT / "outputs/wp9_cross_tissue_integrity_audit.json"


def sha256(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    manifest = json.loads(
        (OUT / "cross_tissue_audit_manifest.json").read_text(encoding="utf-8")
    )
    datasets = {}
    for item in manifest["datasets"]:
        path = pathlib.Path(item["path"])
        adata = ad.read_h5ad(path)
        datasets[item["dataset"]] = {
            "shape": list(adata.shape),
            "sha256_matches": sha256(path) == item["sha256"],
            "raw_integer_counts": bool(
                np.allclose(adata.X.data, np.rint(adata.X.data))
            ),
            "finite_values": bool(np.isfinite(adata.X.data).all()),
        }

    gene_frames = {
        name: pd.read_csv(OUT / f"{name}_gene_visibility_summary.csv")
        for name in ["heart", "pbmc"]
    }
    gene_sums = {
        name: frame.groupby("model")["percent_genes"].sum().round(8).to_dict()
        for name, frame in gene_frames.items()
    }
    cell_frames = {
        name: pd.read_csv(OUT / f"{name}_cell_visibility.csv.gz")
        for name in ["heart", "pbmc"]
    }
    visibility_bounds = {
        name: {
            "min": float(frame["visible_expression_fraction"].min()),
            "max": float(frame["visible_expression_fraction"].max()),
            "finite": bool(np.isfinite(frame["visible_expression_fraction"]).all()),
        }
        for name, frame in cell_frames.items()
    }

    conventional = pd.read_csv(OUT / "cross_tissue_conventional_metrics.csv")
    foundation = pd.read_csv(OUT / "cross_tissue_foundation_metrics.csv")
    combined = pd.read_csv(OUT / "cross_tissue_all_metrics.csv")
    embeddings = {}
    for name in ["heart", "pbmc"]:
        for model in ["geneformer", "scgpt"]:
            path = OUT / f"embeddings/{name}_{model}_embeddings.npy"
            array = np.load(path)
            meta = json.loads(
                (OUT / f"embeddings/{name}_{model}_metadata.json").read_text(
                    encoding="utf-8"
                )
            )
            embeddings[f"{name}_{model}"] = {
                "shape": list(array.shape),
                "finite": bool(np.isfinite(array).all()),
                "elapsed_s": meta.get("elapsed_s"),
                "n_cells_matches": len(array) == int(meta.get("n_cells", -1)),
            }

    checks = {
        "datasets": datasets,
        "gene_visibility_sums_to_100": all(
            all(abs(float(v) - 100.0) < 1e-5 for v in values.values())
            for values in gene_sums.values()
        ),
        "cell_visibility_bounds": visibility_bounds,
        "conventional_metrics": {
            "rows": len(conventional),
            "finite": bool(np.isfinite(conventional["balanced_accuracy"]).all()),
            "in_0_1": bool(conventional["balanced_accuracy"].between(0, 1).all()),
        },
        "foundation_metrics": {
            "rows": len(foundation),
            "finite": bool(np.isfinite(foundation["balanced_accuracy"]).all()),
            "in_0_1": bool(foundation["balanced_accuracy"].between(0, 1).all()),
        },
        "combined_metrics": {
            "rows": len(combined),
            "methods": sorted(combined["method"].unique().tolist()),
        },
        "embeddings": embeddings,
        "pbmc_panel_constraint_recorded": any(
            "preselected" in value
            for value in manifest.get("interpretation_constraints", [])
        ),
    }
    checks["status"] = "PASS"
    required_true = [
        item["sha256_matches"]
        and item["raw_integer_counts"]
        and item["finite_values"]
        for item in datasets.values()
    ] + [
        checks["gene_visibility_sums_to_100"],
        checks["conventional_metrics"]["finite"],
        checks["conventional_metrics"]["in_0_1"],
        checks["foundation_metrics"]["finite"],
        checks["foundation_metrics"]["in_0_1"],
        checks["pbmc_panel_constraint_recorded"],
    ] + [
        item["finite"] and item["n_cells_matches"]
        for item in embeddings.values()
    ] + [
        item["finite"]
        and item["min"] >= 0
        and item["max"] <= 1
        for item in visibility_bounds.values()
    ]
    if not all(required_true):
        checks["status"] = "FAIL"
    AUDIT.write_text(json.dumps(checks, indent=2), encoding="utf-8")
    print(json.dumps(checks, indent=2))
    if checks["status"] != "PASS":
        raise SystemExit("WP9 integrity audit failed")


if __name__ == "__main__":
    main()
