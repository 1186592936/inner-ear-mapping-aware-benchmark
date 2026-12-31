"""Audit expanded checkpoint embeddings, labels and statistical outputs."""

from __future__ import annotations

import hashlib
import json
import pathlib

import numpy as np
import pandas as pd


ROOT = pathlib.Path(__file__).resolve().parents[2]
WP2 = ROOT / "work/wp2"
WP10 = ROOT / "work/wp10_checkpoint_expansion"
OUT = WP10 / "evaluation"
AUDIT = ROOT / "outputs/wp10_checkpoint_expansion_integrity_audit.json"


def sha256(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def embedding_status(path: pathlib.Path, expected_rows: int) -> dict:
    array = np.load(path)
    return {
        "path": str(path),
        "rows": int(array.shape[0]),
        "dimensions": int(array.shape[1]),
        "finite": bool(np.isfinite(array).all()),
        "expected_rows": expected_rows,
        "status": "PASS"
        if array.shape[0] == expected_rows and np.isfinite(array).all()
        else "FAIL",
    }


def main() -> None:
    mouse = {
        "Geneformer-V1-10M": WP2 / "geneformer_v1_10m_embeddings_ncbi301.npy",
        "Geneformer-V2-104M": WP2 / "geneformer_v2_104m_embeddings_ncbi301.npy",
        "Geneformer-V2-316M": WP2 / "geneformer_v2_316m_embeddings_ncbi301.npy",
        "scGPT whole-human": WP2 / "scgpt_whole_human_embeddings_ncbi301.npy",
        "scGPT brain": WP2 / "scgpt_brain_embeddings_ncbi301.npy",
    }
    human = {
        "Geneformer-V1-10M": WP10 / "embeddings/geneformer_v1_10m_human1677_embeddings.npy",
        "Geneformer-V2-104M": ROOT / "work/wp3/gse207817_raw/geneformer_embeddings.npy",
        "Geneformer-V2-316M": WP10 / "embeddings/geneformer_v2_316m_human1677_embeddings.npy",
        "scGPT whole-human": ROOT / "work/wp3/gse207817_raw/scgpt_embeddings.npy",
        "scGPT brain": WP10 / "embeddings/scgpt_brain_human1677_embeddings.npy",
    }
    embeddings = {
        "mouse301": {
            name: embedding_status(path, 301) for name, path in mouse.items()
        },
        "human1677": {
            name: embedding_status(path, 1677) for name, path in human.items()
        },
    }
    mouse_metrics = pd.read_csv(
        OUT / "expanded_checkpoint_mouse301_metrics.csv"
    )
    human_metrics = pd.read_csv(
        OUT / "expanded_checkpoint_human1677_metrics.csv"
    )
    paired = pd.read_csv(
        OUT / "expanded_checkpoint_paired_bootstrap.csv"
    )
    inventory = pd.read_csv(WP10 / "model_inventory.csv")
    metrics = pd.concat([mouse_metrics, human_metrics], ignore_index=True)
    checks = {
        "inventory": {
            "rows": len(inventory),
            "families": sorted(inventory["family"].unique().tolist()),
            "status": "PASS"
            if len(inventory) == 5 and inventory["weights_sha256"].nunique() == 5
            else "FAIL",
        },
        "embeddings": embeddings,
        "metrics": {
            "mouse_rows": len(mouse_metrics),
            "human_rows": len(human_metrics),
            "finite": bool(
                np.isfinite(metrics["balanced_accuracy"]).all()
                and np.isfinite(metrics["macro_f1"]).all()
            ),
            "in_unit_interval": bool(
                metrics["balanced_accuracy"].between(0, 1).all()
                and metrics["macro_f1"].between(0, 1).all()
            ),
            "status": "PASS"
            if len(mouse_metrics) == 10
            and len(human_metrics) == 40
            and np.isfinite(metrics["balanced_accuracy"]).all()
            and metrics["balanced_accuracy"].between(0, 1).all()
            else "FAIL",
        },
        "paired_bootstrap": {
            "rows": len(paired),
            "finite": bool(
                np.isfinite(
                    paired[
                        ["delta_pp", "ci95_low_pp", "ci95_high_pp"]
                    ].to_numpy()
                ).all()
            ),
            "ordered_intervals": bool(
                (
                    paired["ci95_low_pp"] <= paired["delta_pp"]
                ).all()
                and (
                    paired["delta_pp"] <= paired["ci95_high_pp"]
                ).all()
            ),
            "status": "PASS"
            if len(paired) == 24
            and np.isfinite(paired["delta_pp"]).all()
            and (paired["ci95_low_pp"] <= paired["delta_pp"]).all()
            and (paired["delta_pp"] <= paired["ci95_high_pp"]).all()
            else "FAIL",
        },
    }
    checks["status"] = (
        "PASS"
        if all(
            value["status"] == "PASS"
            for value in checks.values()
            if isinstance(value, dict) and "status" in value
        )
        and all(
            item["status"] == "PASS"
            for dataset in embeddings.values()
            for item in dataset.values()
        )
        else "FAIL"
    )
    AUDIT.write_text(json.dumps(checks, indent=2), encoding="utf-8")
    print(json.dumps(checks, indent=2))
    if checks["status"] != "PASS":
        raise SystemExit("WP10 audit failed")


if __name__ == "__main__":
    main()
