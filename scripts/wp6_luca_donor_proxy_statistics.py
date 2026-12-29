"""Donor-cluster statistics for the Luca adult-utricle external cohort.

The three analyzed samples have one uniquely reconciled specimen per
condition and distinct operational donor proxies (see
audit_luca_official_metadata.py).  This script therefore keeps two analyses
separate:

1. fixed source-trained label transfer, evaluated across the three donor
   clusters without any target-label fitting; and
2. within-target leave-one-donor-proxy-out fits, where each held specimen is
   tested by a model fitted only on the other two specimens.

Intervals are percentile donor-cluster bootstraps. With only three clusters,
these intervals are deliberately coarse and cannot create donor-level
precision that the cohort does not contain.
"""

from __future__ import annotations

import json
import pathlib
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score


ROOT = pathlib.Path(__file__).resolve().parents[2]
LUCA = ROOT / "work/wp3/luca_external"
PROCESSED = ROOT / "work/wp6/external_luca"
RAW = ROOT / "work/wp6/raw_reprocessing"
OUT = ROOT / "work/wp6/statistics/luca_donor_proxy"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 20261227
N_BOOTSTRAP = 20_000


def normalize_model(value: str) -> str:
    mapping = {
        "HVG2000_logistic": "HVG2000_logistic",
        "HVG2000_logistic_trainfold_rawUMI": "HVG2000_logistic",
        "geneformer": "Geneformer",
        "Geneformer_rawUMI": "Geneformer",
        "scgpt": "scGPT",
        "scGPT_rawUMI": "scGPT",
        "scANVI_B": "scANVI_B",
        "scANVI_B_rawUMI": "scANVI_B",
    }
    if value not in mapping:
        raise ValueError(f"Unrecognized model label: {value}")
    return mapping[value]


def load_processed_fixed() -> pd.DataFrame:
    frozen = pd.read_csv(PROCESSED / "external_predictions.csv.gz")
    frozen = frozen[frozen["evaluation"].eq("external")].copy()
    # The frozen prediction table was written in the same cell order as obs.csv.
    if len(frozen) % 3:
        raise ValueError("Processed prediction table has unexpected length")
    n_cells = len(frozen) // 3
    obs = pd.read_csv(LUCA / "obs.csv", index_col=0)
    if len(obs) != n_cells:
        raise ValueError("Cannot align processed predictions to observations")
    cell_order = np.tile(obs.index.to_numpy(), 3)
    frozen["cell"] = cell_order
    scanvi = pd.read_csv(PROCESSED / "external_scanvi_predictions.csv.gz")
    scanvi["model"] = "scANVI_B"
    frame = pd.concat([frozen, scanvi], ignore_index=True)
    reconciliation = pd.read_csv(LUCA / "sample_barcode_reconciliation.csv")
    frame = frame.merge(
        reconciliation[["cell", "raw_sample"]],
        on="cell",
        how="left",
        validate="many_to_one",
    )
    # The published processed embedding contains 156 barcodes that cannot be
    # assigned to one deposited specimen. They remain in the unrestricted
    # source-transfer benchmark but cannot contribute to a donor-held-out
    # analysis.
    frame = frame[
        frame["raw_sample"].notna() & frame["raw_sample"].ne("unresolved")
    ].copy()
    if frame.groupby(["model", "cell"]).size().max() != 1:
        raise ValueError("Cell-to-donor-proxy mapping is not one-to-one")
    if len(frame) != 4 * 5291:
        raise ValueError("Unexpected uniquely reconciled processed cell count")
    frame["model"] = frame["model"].map(normalize_model)
    frame = frame.rename(columns={"raw_sample": "donor_proxy_sample"})
    return frame[
        [
            "model",
            "donor_proxy_sample",
            "true_label",
            "predicted_label",
        ]
    ]


def load_raw_fixed() -> pd.DataFrame:
    frozen = pd.read_csv(RAW / "external_predictions.csv.gz")
    frozen = frozen[frozen["evaluation"].eq("external")].copy()
    frozen = frozen.rename(columns={"group": "donor_proxy_sample"})
    scanvi = pd.read_csv(
        RAW / "luca_external_scanvi/external_scanvi_predictions.csv.gz"
    ).rename(columns={"raw_sample": "donor_proxy_sample"})
    scanvi["model"] = "scANVI_B_rawUMI"
    frame = pd.concat(
        [
            frozen[["model", "donor_proxy_sample", "true_label", "predicted_label"]],
            scanvi[["model", "donor_proxy_sample", "true_label", "predicted_label"]],
        ],
        ignore_index=True,
    )
    frame["model"] = frame["model"].map(normalize_model)
    return frame


def confusion_counts(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    classes = np.array(["Hair", "Supporting"], dtype=object)
    counts = {}
    for model, part in frame.groupby("model"):
        matrix = np.zeros((2, 2), dtype=np.int64)
        for i, truth in enumerate(classes):
            for j, prediction in enumerate(classes):
                matrix[i, j] = np.sum(
                    part["true_label"].eq(truth)
                    & part["predicted_label"].eq(prediction)
                )
        counts[model] = matrix
    return counts


def bootstrap_compositions(
    rng: np.random.Generator, n_clusters: int, n_boot: int
) -> np.ndarray:
    return rng.multinomial(
        n_clusters, np.repeat(1 / n_clusters, n_clusters), size=n_boot
    )


def ba_from_confusions(
    model_confusions: dict[str, list[np.ndarray]], compositions: np.ndarray
) -> dict[str, np.ndarray]:
    output = {}
    for model, cluster_matrices in model_confusions.items():
        # composition x cluster x truth x prediction
        weighted = np.einsum(
            "bc,cij->bij",
            compositions,
            np.stack(cluster_matrices, axis=0),
            optimize=True,
        )
        recalls = np.diagonal(weighted, axis1=1, axis2=2) / weighted.sum(axis=2)
        output[model] = recalls.mean(axis=1)
    return output


def audit_fixed(
    label: str, frame: pd.DataFrame, rng: np.random.Generator
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    samples = sorted(frame["donor_proxy_sample"].unique())
    if len(samples) != 3:
        raise ValueError(f"{label}: expected three donor clusters")
    per_donor = []
    model_confusions: dict[str, list[np.ndarray]] = {}
    for model, part in frame.groupby("model"):
        cluster_matrices = []
        for sample in samples:
            local = part[part["donor_proxy_sample"].eq(sample)]
            matrix = np.zeros((2, 2), dtype=np.int64)
            for i, truth in enumerate(["Hair", "Supporting"]):
                for j, prediction in enumerate(["Hair", "Supporting"]):
                    matrix[i, j] = np.sum(
                        local["true_label"].eq(truth)
                        & local["predicted_label"].eq(prediction)
                    )
            cluster_matrices.append(matrix)
            per_donor.append(
                {
                    "representation": label,
                    "estimand": "fixed_source_to_target",
                    "model": model,
                    "donor_proxy_sample": sample,
                    "n": len(local),
                    "accuracy": accuracy_score(
                        local["true_label"], local["predicted_label"]
                    ),
                    "balanced_accuracy": balanced_accuracy_score(
                        local["true_label"], local["predicted_label"]
                    ),
                    **{
                        f"n_{truth}": int(local["true_label"].eq(truth).sum())
                        for truth in ["Hair", "Supporting"]
                    },
                }
            )
        model_confusions[model] = cluster_matrices

    compositions = bootstrap_compositions(rng, len(samples), N_BOOTSTRAP)
    boot_ba = ba_from_confusions(model_confusions, compositions)
    summary = []
    for model, matrices in model_confusions.items():
        matrix = np.sum(np.stack(matrices, axis=0), axis=0)
        recalls = np.diag(matrix) / matrix.sum(axis=1)
        pooled = float(recalls.mean())
        values = boot_ba[model]
        summary.append(
            {
                "representation": label,
                "estimand": "fixed_source_to_target",
                "model": model,
                "n": int(matrix.sum()),
                "n_donor_clusters": len(samples),
                "pooled_balanced_accuracy": pooled,
                "donor_macro_balanced_accuracy": float(
                    np.mean(
                        [
                            np.trace(m) / m.sum(axis=1).sum()
                            if False
                            else np.mean(np.diag(m) / m.sum(axis=1))
                            for m in matrices
                        ]
                    )
                ),
                "cluster_bootstrap_lo95": float(np.quantile(values, 0.025)),
                "cluster_bootstrap_hi95": float(np.quantile(values, 0.975)),
                "n_donor_bootstrap": N_BOOTSTRAP,
                "donor_ba_sd": float(
                    np.std(
                        [
                            np.mean(np.diag(m) / m.sum(axis=1))
                            for m in matrices
                        ],
                        ddof=1,
                    )
                ),
            }
        )

    pairwise = []
    models = sorted(model_confusions)
    for first, second in combinations(models, 2):
        delta = boot_ba[first] - boot_ba[second]
        point = next(
            row["pooled_balanced_accuracy"]
            for row in summary
            if row["model"] == first
        ) - next(
            row["pooled_balanced_accuracy"]
            for row in summary
            if row["model"] == second
        )
        pairwise.append(
            {
                "representation": label,
                "estimand": "fixed_source_to_target",
                "model_first": first,
                "model_second": second,
                "delta_balanced_accuracy": point,
                "paired_cluster_bootstrap_lo95": float(
                    np.quantile(delta, 0.025)
                ),
                "paired_cluster_bootstrap_hi95": float(
                    np.quantile(delta, 0.975)
                ),
                "n_donor_bootstrap": N_BOOTSTRAP,
            }
        )
    return pd.DataFrame(per_donor), pd.DataFrame(summary), pd.DataFrame(pairwise)


def audit_leave_donor(
    label: str, path: pathlib.Path, rng: np.random.Generator
) -> tuple[pd.DataFrame, pd.DataFrame]:
    frame = pd.read_csv(path)
    records = []
    summary = []
    samples = sorted(frame["held_out_sample"].unique())
    if len(samples) != 3:
        raise ValueError(f"{label}: expected three held-out donors")
    for model, part in frame.groupby("model"):
        part = part.set_index("held_out_sample").loc[samples]
        values = part["balanced_accuracy"].to_numpy()
        boot = values[rng.integers(0, len(samples), size=(N_BOOTSTRAP, len(samples)))].mean(
            axis=1
        )
        summary.append(
            {
                "representation": label,
                "estimand": "leave_one_donor_proxy_out_target_fit",
                "model": normalize_model(model),
                "n_donor_clusters": len(samples),
                "donor_macro_balanced_accuracy": float(values.mean()),
                "donor_ba_sd": float(values.std(ddof=1)),
                "donor_ba_min": float(values.min()),
                "donor_ba_max": float(values.max()),
                "cluster_bootstrap_lo95": float(np.quantile(boot, 0.025)),
                "cluster_bootstrap_hi95": float(np.quantile(boot, 0.975)),
                "n_donor_bootstrap": N_BOOTSTRAP,
            }
        )
        for sample, row in part.iterrows():
            records.append(
                {
                    "representation": label,
                    "estimand": "leave_one_donor_proxy_out_target_fit",
                    "model": normalize_model(model),
                    "held_out_donor_proxy_sample": sample,
                    "n": int(row["n"]),
                    "balanced_accuracy": float(row["balanced_accuracy"]),
                    "accuracy": float(row["accuracy"]),
                    "hair_recall": float(row["hair_recall"]),
                }
            )
    return pd.DataFrame(records), pd.DataFrame(summary)


def main() -> None:
    rng = np.random.default_rng(SEED)
    registry = pd.read_csv(ROOT / "work/wp3/luca_official_metadata/luca_donor_proxy_registry.csv")
    registry = registry[registry["in_label_transfer_analysis"]].copy()
    registry[
        [
            "donor_proxy_id",
            "official_sample_id",
            "raw_sample",
            "age",
            "sex",
            "side",
            "condition_group",
            "treatment",
            "gsm",
            "biosample",
            "unique_reconciled_cells",
        ]
    ].to_csv(OUT / "donor_proxy_cluster_registry.csv", index=False)

    fixed_per_donor = []
    fixed_summary = []
    fixed_pairwise = []
    for label, frame in [
        ("processed_gEAR_reconciled", load_processed_fixed()),
        ("raw_UMI", load_raw_fixed()),
    ]:
        per_donor, summary, pairwise = audit_fixed(label, frame, rng)
        fixed_per_donor.append(per_donor)
        fixed_summary.append(summary)
        fixed_pairwise.append(pairwise)
    per_donor = pd.concat(fixed_per_donor, ignore_index=True)
    fixed = pd.concat(fixed_summary, ignore_index=True)
    pairwise = pd.concat(fixed_pairwise, ignore_index=True)
    per_donor.to_csv(OUT / "fixed_transfer_per_donor_metrics.csv", index=False)
    fixed.to_csv(OUT / "fixed_transfer_donor_cluster_bootstrap.csv", index=False)
    pairwise.to_csv(
        OUT / "fixed_transfer_paired_donor_cluster_bootstrap.csv", index=False
    )

    leave_per_donor = []
    leave_summary = []
    for label, path in [
        (
            "processed_gEAR_reconciled",
            PROCESSED / "external_leave_sample_metrics.csv",
        ),
        (
            "raw_UMI",
            RAW / "external_leave_sample_metrics.csv",
        ),
    ]:
        per_donor_l, summary_l = audit_leave_donor(label, path, rng)
        leave_per_donor.append(per_donor_l)
        leave_summary.append(summary_l)
    leave_per_donor = pd.concat(leave_per_donor, ignore_index=True)
    leave_summary = pd.concat(leave_summary, ignore_index=True)
    leave_per_donor = leave_per_donor.merge(
        registry[
            [
                "raw_sample",
                "donor_proxy_id",
                "official_sample_id",
                "age",
                "sex",
                "condition_group",
            ]
        ],
        left_on="held_out_donor_proxy_sample",
        right_on="raw_sample",
        how="left",
        validate="many_to_one",
    )
    leave_per_donor.to_csv(
        OUT / "leave_one_donor_proxy_out_per_donor_metrics.csv", index=False
    )
    leave_summary.to_csv(
        OUT / "leave_one_donor_proxy_out_cluster_bootstrap.csv", index=False
    )

    metadata = {
        "audit_script": "work/scripts/audit_luca_official_metadata.py",
        "statistics_script": "work/scripts/wp6_luca_donor_proxy_statistics.py",
        "donor_proxy_definition": (
            "For the three uniquely reconciled samples, one official "
            "deposited specimen ID per operational donor proxy; this is not "
            "a private medical-record identifier."
        ),
        "n_donor_proxies": 3,
        "conditions_per_donor_proxy": {
            "GSM7805921_time0_2": "Time0",
            "GSM7805922_control_1": "Control",
            "GSM7805925_treated_2": "Treated",
        },
        "condition_balance": (
            "There is one analyzed donor proxy per condition. Balanced "
            "accuracy weights Hair and Supporting recall equally within "
            "each donor; donor-macro summaries weight the three conditions "
            "equally."
        ),
        "bootstrap": (
            f"{N_BOOTSTRAP} paired percentile donor-cluster bootstraps; "
            "donor clusters, not cells, are resampled. With three clusters, "
            "intervals have deliberately coarse resolution."
        ),
        "random_seed": SEED,
        "target_labels_used_for_fixed_source_transfer": False,
        "fixed_transfer_boundary": (
            "The frozen-head rows use no target labels for classifier fitting; "
            "scANVI_B is a separate semi-supervised reference-mapping method "
            "that uses unlabeled target cells. Processed fixed-transfer "
            "summaries are restricted to the 5,291 uniquely reconciled cells; "
            "the primary unrestricted processed benchmark remains 5,447 cells."
        ),
        "leave_one_out_scope": (
            "Each leave-one-donor-proxy-out classifier is fitted on labels "
            "from the other two donor proxies and tested on the held-out "
            "donor proxy."
        ),
    }
    (OUT / "metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    lines = [
        "# Luca donor-proxy audit and cluster statistics",
        "",
        "The official supplement, transparent peer-review record and GEO "
        "primary-sample records identify three analyzed labeled specimens "
        "as distinct operational donor proxies. Exact age, sex, side, "
        "clinical description and treatment are in "
        "`donor_proxy_cluster_registry.csv`.",
        "",
        "## Leave-one-donor-proxy-out target fits",
        "",
        leave_summary.to_markdown(index=False, floatfmt=".4f"),
        "",
        "## Fixed source-trained transfer",
        "",
        fixed.to_markdown(index=False, floatfmt=".4f"),
    ]
    (OUT / "luca_donor_proxy_statistics.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print(leave_summary.to_string(index=False))
    print("\nFixed transfer")
    print(fixed.to_string(index=False))
    print("\nPaired fixed-transfer cluster bootstrap")
    print(pairwise.to_string(index=False))


if __name__ == "__main__":
    main()
