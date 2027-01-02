"""Summarize independent-family external validation on HIEDRA and Luca."""

from __future__ import annotations

import json
import pathlib

import pandas as pd


ROOT = pathlib.Path(__file__).resolve().parents[2]
INDEP = ROOT / "work/wp11_independent_models"
OUT = INDEP / "synthesis_external"
OUT.mkdir(parents=True, exist_ok=True)


def collect_target(target):
    if target == "hiedra":
        base = pd.read_csv(ROOT / "work/wp6/external_hiedra/external_transfer_metrics.csv")
        rows = base[["model", "n", "accuracy", "balanced_accuracy", "macro_f1", "hair_recall"]].copy()
        rows = rows.rename(
            columns={"model": "model"}
        )
        scanvi = pd.read_csv(ROOT / "work/wp6/external_hiedra/external_scanvi_metrics.csv").iloc[[0]]
        rows = pd.concat(
            [
                rows,
                pd.DataFrame(
                    [
                        {
                            "model": "scANVI_source_trained",
                            "n": int(scanvi["n_target"].iloc[0]),
                            "accuracy": scanvi["accuracy"].iloc[0],
                            "balanced_accuracy": scanvi["balanced_accuracy"].iloc[0],
                            "macro_f1": scanvi["macro_f1"].iloc[0],
                            "hair_recall": None,
                        }
                    ]
                ),
            ],
            ignore_index=True,
        )
    else:
        rows = pd.read_csv(ROOT / "work/wp6/raw_reprocessing/external_transfer_metrics.csv").copy()
        scanvi = pd.read_csv(
            ROOT / "work/wp6/raw_reprocessing/luca_external_scanvi/external_scanvi_metrics.csv"
        ).iloc[[0]]
        rows = pd.concat(
            [
                rows,
                pd.DataFrame(
                    [
                        {
                            "model": "scANVI_source_trained",
                            "n": int(scanvi["n_target"].iloc[0]),
                            "accuracy": scanvi["accuracy"].iloc[0],
                            "balanced_accuracy": scanvi["balanced_accuracy"].iloc[0],
                            "macro_f1": scanvi["macro_f1"].iloc[0],
                            "hair_recall": None,
                        }
                    ]
                ),
            ],
            ignore_index=True,
        )
    for family, folder, label in [
        ("uce", "uce", "UCE_4layer"),
        ("scfoundation", "scfoundation", "scFoundation"),
        ("scbert", "scbert", "scBERT"),
    ]:
        path = INDEP / folder / f"external_{target}" / "transfer_metrics.csv"
        if path.exists():
            item = pd.read_csv(path).iloc[[0]].copy()
            item["model"] = label
            rows = pd.concat(
                [
                    rows,
                    item[["model", "n", "accuracy", "balanced_accuracy", "macro_f1", "hair_recall"]],
                ],
                ignore_index=True,
            )
    rows["target"] = target
    return rows


def main():
    hiedra = collect_target("hiedra")
    luca = collect_target("luca")
    all_rows = pd.concat([hiedra, luca], ignore_index=True)
    all_rows.to_csv(OUT / "external_independent_family_transfer.csv", index=False)
    donor_rows = []
    for folder, label in [("uce", "UCE_4layer"), ("scfoundation", "scFoundation"), ("scbert", "scBERT")]:
        path = INDEP / folder / "external_luca" / "leave_one_donor_proxy_out_summary.csv"
        if path.exists():
            item = pd.read_csv(path).iloc[[0]].copy()
            item["model"] = label
            donor_rows.append(item)
    if donor_rows:
        pd.concat(donor_rows, ignore_index=True).to_csv(
            OUT / "luca_independent_family_leave_one_donor_proxy_out.csv", index=False
        )
    summary = {
        "status": "completed",
        "targets": ["HIEDRA fetal vestibular", "Luca adult utricle raw UMI"],
        "target_label_used_for_source_training": False,
        "models": sorted(all_rows["model"].unique().tolist()),
        "n_hiedra": 2692,
        "n_luca": 5291,
    }
    (OUT / "manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(all_rows.to_string(index=False))


if __name__ == "__main__":
    main()
