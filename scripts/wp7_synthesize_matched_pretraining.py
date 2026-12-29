"""Audit, summarize and plot the enhanced matched-pretraining ablation.

The analysis deliberately keeps pretraining seeds as the biological-like
experimental clusters for this synthetic mechanism experiment. Downstream
splits are computational repeats and are summarized within each cluster.
With three pretraining seeds, exact two-sided sign-flip tests cannot return a
p value below 0.25; this mathematical limit is reported rather than hidden.
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import re
from itertools import product

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd


ROOT = pathlib.Path(__file__).resolve().parents[2]
WP7 = ROOT / "work/wp7/matched_pretraining/enhanced"
OUT = ROOT / "work/wp7/matched_pretraining/synthesis"
FIG = ROOT / "outputs/manuscript_figures_extended"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

ARMS = [
    "random_init",
    "inner_ear_pretrained",
    "shuffled_pretrained",
]
ARM_LABELS = {
    "random_init": "Random initialization",
    "inner_ear_pretrained": "Real inner-ear corpus",
    "shuffled_pretrained": "Shuffled matched corpus",
}
ARM_COLORS = {
    "random_init": "#7F7F7F",
    "inner_ear_pretrained": "#0072B2",
    "shuffled_pretrained": "#D55E00",
}
CONTRASTS = [
    ("inner_ear_pretrained", "random_init"),
    ("inner_ear_pretrained", "shuffled_pretrained"),
    ("shuffled_pretrained", "random_init"),
]
N_BOOTSTRAP = 20_000
SEED = 20261228


def file_sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def exact_sign_flip_p(cluster_differences: np.ndarray) -> float:
    observed = abs(float(np.mean(cluster_differences)))
    null = []
    for signs in product([-1.0, 1.0], repeat=len(cluster_differences)):
        null.append(abs(float(np.mean(np.asarray(signs) * cluster_differences))))
    return float(np.mean(np.asarray(null) >= observed - 1e-15))


def paired_summary(
    frame: pd.DataFrame,
    unit_columns: list[str],
    index_columns: list[str],
    arm_first: str,
    arm_second: str,
    metric: str = "balanced_accuracy",
) -> dict:
    subset = frame[frame["arm"].isin([arm_first, arm_second])].copy()
    duplicated = subset.duplicated(
        index_columns + ["arm"] + unit_columns, keep=False
    )
    if duplicated.any():
        raise ValueError("Paired contrast contains duplicated units")
    wide = subset.pivot(
        index=index_columns + unit_columns,
        columns="arm",
        values=metric,
    )
    if wide[[arm_first, arm_second]].isna().any().any():
        raise ValueError("Paired contrast is incomplete")
    wide["difference"] = wide[arm_first] - wide[arm_second]
    cluster_columns = unit_columns[:1]
    cluster_means = (
        wide.groupby(level=cluster_columns)["difference"].mean().sort_index()
    )
    values = cluster_means.to_numpy()
    rng = np.random.default_rng(
        SEED
        + sum(ord(char) for char in f"{arm_first}:{arm_second}:{metric}") * 1009
    )
    draws = rng.integers(0, len(values), size=(N_BOOTSTRAP, len(values)))
    boot = values[draws].mean(axis=1)
    return {
        "model_first": arm_first,
        "model_second": arm_second,
        "metric": metric,
        "n_pretraining_seed_clusters": len(values),
        "n_paired_downstream_runs": len(wide),
        "difference_mean": float(wide["difference"].mean()),
        "cluster_mean_sd": float(values.std(ddof=1)),
        "cluster_mean_min": float(values.min()),
        "cluster_mean_max": float(values.max()),
        "n_positive_clusters": int(np.sum(values > 0)),
        "n_negative_clusters": int(np.sum(values < 0)),
        "cluster_bootstrap_lo95": float(np.quantile(boot, 0.025)),
        "cluster_bootstrap_hi95": float(np.quantile(boot, 0.975)),
        "exact_two_sided_sign_flip_p": exact_sign_flip_p(values),
        "sign_flip_resolution_note": (
            "Exact two-sided resolution with three clusters is 0.25"
        ),
        "n_bootstrap": N_BOOTSTRAP,
    }


def embedding_geometry() -> pd.DataFrame:
    records = []
    for path in sorted(WP7.glob("*_human_embeddings.npy")):
        match = re.fullmatch(
            r"(d\d+)_(random_init|inner_ear_pretrained|shuffled_pretrained)"
            r"_seed(\d+)_human_embeddings\.npy",
            path.name,
        )
        if not match:
            continue
        architecture, arm, seed = match.groups()
        array = np.load(path).astype(np.float64)
        if not np.isfinite(array).all():
            raise ValueError(f"Non-finite embedding: {path}")
        centered = array - array.mean(axis=0, keepdims=True)
        singular = np.linalg.svd(centered, compute_uv=False)
        eigenvalues = singular**2
        probabilities = eigenvalues / eigenvalues.sum()
        positive = probabilities[probabilities > 0]
        effective_rank = float(np.exp(-np.sum(positive * np.log(positive))))
        records.append(
            {
                "architecture": architecture,
                "arm": arm,
                "base_seed": int(seed),
                "n_cells": array.shape[0],
                "dimension": array.shape[1],
                "mean_norm": float(np.linalg.norm(array, axis=1).mean()),
                "embedding_total_variance": float(array.var(axis=0).sum()),
                "effective_rank": effective_rank,
                "rank_fraction": effective_rank / array.shape[1],
                "sha256": file_sha256(path),
            }
        )
    frame = pd.DataFrame(records)
    expected = 2 * 3 * 3
    if len(frame) != expected:
        raise ValueError(
            f"Expected {expected} embedding diagnostics, found {len(frame)}"
        )
    return frame


def validate_completeness(metrics: pd.DataFrame) -> None:
    required_columns = {
        "architecture",
        "arm",
        "base_seed",
        "regime",
        "label_budget",
        "train_test",
        "accuracy",
        "balanced_accuracy",
        "macro_f1",
    }
    if not required_columns.issubset(metrics.columns):
        raise ValueError("WP7 metrics table has missing columns")
    if not np.isfinite(
        metrics[["accuracy", "balanced_accuracy", "macro_f1"]].to_numpy()
    ).all():
        raise ValueError("WP7 metrics contain non-finite values")
    if set(metrics["architecture"]) != {"d64", "d128"}:
        raise ValueError("Both d64 and d128 are required")
    if set(metrics["arm"]) != set(ARMS):
        raise ValueError("All three matched-pretraining arms are required")
    if set(metrics["base_seed"].astype(int)) != {11, 12, 13}:
        raise ValueError("Three pretraining seeds are required")
    frozen = metrics[metrics["regime"].eq("frozen")]
    finetuned = metrics[metrics["regime"].eq("finetuned")]
    if len(frozen) != 54:
        raise ValueError(f"Expected 54 frozen rows, found {len(frozen)}")
    if len(finetuned) != 108:
        raise ValueError(
            f"Expected 108 fine-tuned rows, found {len(finetuned)}"
        )
    if set(frozen["train_test"]) != {
        "stratified5",
        "leave_one_sample",
        "cross_condition",
    }:
        raise ValueError("Frozen evaluation schemes are incomplete")
    if set(finetuned["label_budget"]) != {"all", "0.25"}:
        raise ValueError("Both fine-tuning label budgets are required")


def plot_results(
    metrics: pd.DataFrame,
    contrasts: pd.DataFrame,
    permutation: pd.DataFrame,
    geometry: pd.DataFrame,
    metadata: dict,
) -> tuple[pathlib.Path, pathlib.Path]:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig = plt.figure(figsize=(13.2, 9.6))
    grid = fig.add_gridspec(2, 2, hspace=0.58, wspace=0.50)
    fig.subplots_adjust(top=0.87, bottom=0.10, left=0.075, right=0.985)

    # (a) pretraining loss: matched real versus shuffled corpora
    ax = fig.add_subplot(grid[0, 0])
    for architecture in ["d64", "d128"]:
        arch_history = metadata["pretrain_history"][architecture.replace("d", "")]
        for arm, key, linestyle in [
            ("inner_ear_pretrained", "real", "-"),
            ("shuffled_pretrained", "shuffled", "--"),
        ]:
            losses = np.asarray(
                [
                    arch_history[str(seed)][key]["losses"]
                    for seed in [11, 12, 13]
                ]
            )
            x = np.arange(1, losses.shape[1] + 1)
            ax.plot(
                x,
                losses.mean(axis=0),
                color=ARM_COLORS[arm],
                linestyle=linestyle,
                linewidth=1.6,
                label=f"{architecture} {ARM_LABELS[arm]}",
            )
            ax.fill_between(
                x,
                losses.mean(axis=0) - losses.std(axis=0, ddof=1),
                losses.mean(axis=0) + losses.std(axis=0, ddof=1),
                color=ARM_COLORS[arm],
                alpha=0.12,
            )
    ax.set_yscale("log")
    ax.set_xlabel("Pretraining epoch")
    ax.set_ylabel("Masked-expression MSE (log scale)")
    ax.set_title("a  Matched pretraining trajectories", loc="left", weight="bold")
    ax.legend(fontsize=5.8, frameon=False, ncol=2)

    # (b) frozen-transfer balanced accuracy
    ax = fig.add_subplot(grid[0, 1])
    frozen = metrics[metrics["regime"].eq("frozen")]
    grouped = (
        frozen.groupby(["architecture", "train_test", "arm"])["balanced_accuracy"]
        .agg(["mean", "std"])
        .reset_index()
    )
    schemes = ["stratified5", "leave_one_sample", "cross_condition"]
    scheme_labels = ["Random", "Leave sample", "Condition"]
    x_positions = []
    tick_labels = []
    cursor = 0.0
    for architecture in ["d64", "d128"]:
        for scheme in schemes:
            x_positions.append(cursor)
            tick_labels.append(scheme_labels[schemes.index(scheme)])
            cursor += 1
        cursor += 0.6
    for arm in ARMS:
        heights = []
        errors = []
        xvals = []
        for architecture in ["d64", "d128"]:
            for index, scheme in enumerate(schemes):
                base = (0 if architecture == "d64" else len(schemes) + 0.6) + index
                xvals.append(base + {"random_init": -0.22, "inner_ear_pretrained": 0, "shuffled_pretrained": 0.22}[arm])
                row = grouped[
                    grouped["architecture"].eq(architecture)
                    & grouped["train_test"].eq(scheme)
                    & grouped["arm"].eq(arm)
                ].iloc[0]
                heights.append(row["mean"])
                errors.append(row["std"] if np.isfinite(row["std"]) else 0)
        ax.bar(
            xvals,
            heights,
            width=0.21,
            yerr=errors,
            color=ARM_COLORS[arm],
            alpha=0.88,
            capsize=1.5,
            linewidth=0.4,
            label=ARM_LABELS[arm],
        )
    ax.set_xticks(x_positions, tick_labels, fontsize=6.5)
    ax.text(
        1.0,
        -0.23,
        "d64",
        transform=ax.get_xaxis_transform(),
        ha="center",
        va="top",
        fontweight="bold",
    )
    ax.text(
        4.6,
        -0.23,
        "d128",
        transform=ax.get_xaxis_transform(),
        ha="center",
        va="top",
        fontweight="bold",
    )
    ax.set_ylim(0.44, 0.83)
    ax.set_ylabel("Frozen-head balanced accuracy")
    ax.set_title("b  Frozen transfer", loc="left", weight="bold")

    # (c) supervised adaptation at two budgets
    ax = fig.add_subplot(grid[1, 0])
    finetuned = metrics[metrics["regime"].eq("finetuned")]
    grouped_ft = (
        finetuned.groupby(
            ["architecture", "label_budget", "arm"], as_index=False
        )["balanced_accuracy"]
        .agg(["mean", "std", "min", "max"])
        .reset_index()
    )
    combos = [
        ("d64", "all"),
        ("d64", "0.25"),
        ("d128", "all"),
        ("d128", "0.25"),
    ]
    positions = np.arange(len(combos))
    for offset, arm in zip([-0.22, 0, 0.22], ARMS):
        rows = []
        for architecture, budget in combos:
            rows.append(
                grouped_ft[
                    grouped_ft["architecture"].eq(architecture)
                    & grouped_ft["label_budget"].eq(budget)
                    & grouped_ft["arm"].eq(arm)
                ].iloc[0]
            )
        ax.bar(
            positions + offset,
            [row["mean"] for row in rows],
            width=0.21,
            yerr=[row["std"] for row in rows],
            color=ARM_COLORS[arm],
            alpha=0.88,
            capsize=1.5,
            linewidth=0.4,
            label=ARM_LABELS[arm],
        )
    ax.set_xticks(
        positions,
        ["d64\nAll labels", "d64\n25% labels", "d128\nAll labels", "d128\n25% labels"],
        fontsize=6.8,
    )
    ax.set_ylim(0.20, 0.82)
    ax.set_ylabel("Supervised adaptation balanced accuracy")
    ax.set_title("c  Frozen initialization versus full adaptation", loc="left", weight="bold")

    # (d) permutation calibration: observed versus within-arm null
    ax = fig.add_subplot(grid[1, 1])
    perm = (
        permutation.groupby(["architecture", "arm"], as_index=False)
        .agg(
            observed=("observed_balanced_accuracy", "mean"),
            null_mean=("null_mean", "mean"),
            null_sd=("null_sd", "mean"),
        )
    )
    labels = []
    y = []
    for architecture in ["d64", "d128"]:
        for arm in ARMS:
            row = perm[
                perm["architecture"].eq(architecture) & perm["arm"].eq(arm)
            ].iloc[0]
            labels.append(
                f"{architecture} "
                + {
                    "random_init": "random",
                    "inner_ear_pretrained": "real corpus",
                    "shuffled_pretrained": "shuffled corpus",
                }[arm]
            )
            y.append(row)
    y_base = np.arange(len(y))
    ax.errorbar(
        [row["null_mean"] for row in y],
        y_base,
        xerr=[row["null_sd"] for row in y],
        fmt="o",
        color="#999999",
        markersize=3,
        capsize=1.5,
        label="Permuted-label null",
    )
    ax.scatter(
        [row["observed"] for row in y],
        y_base,
        color=[ARM_COLORS[arm] for _ in ["d64", "d128"] for arm in ARMS],
        s=26,
        zorder=3,
        label="Observed labels",
    )
    ax.set_yticks(y_base, labels, fontsize=6.4)
    ax.set_xlim(0.35, 1.02)
    ax.set_xlabel("Five-fold balanced accuracy")
    ax.set_title("d  Label-permutation specificity", loc="left", weight="bold")
    ax.legend(fontsize=5.8, frameon=False, loc="lower right")
    fig.legend(
        handles=[
            Patch(facecolor=ARM_COLORS[arm], label=ARM_LABELS[arm])
            for arm in ARMS
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.947),
        ncol=3,
        frameon=False,
        fontsize=7,
    )
    fig.suptitle(
        "Matched miniature pretraining ablation in the inner ear",
        fontsize=12,
        fontweight="bold",
        y=0.995,
    )
    fig.text(
        0.5,
        0.012,
        "Three arms share architecture, tokenizer, parameter count, optimizer, data budget and seeds. "
        "This is a miniature mechanism experiment, not re-pretraining Geneformer or scGPT.",
        ha="center",
        fontsize=6.5,
        color="#444444",
    )
    png = FIG / "extended_matched_pretraining_ablation.png"
    pdf = FIG / "extended_matched_pretraining_ablation.pdf"
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    return png, pdf


def main() -> None:
    metrics_path = WP7 / "matched_pretraining_ablation_metrics.csv"
    permutation_path = WP7 / "label_permutation_controls.csv"
    metadata_path = WP7 / "metadata.json"
    for path in [metrics_path, permutation_path, metadata_path]:
        if not path.exists():
            raise FileNotFoundError(path)
    metrics = pd.read_csv(metrics_path)
    validate_completeness(metrics)
    permutation = pd.read_csv(permutation_path)
    if len(permutation) != 18:
        raise ValueError(
            f"Expected 18 model-level permutation records, found {len(permutation)}"
        )
    if not np.isfinite(
        permutation[["observed_balanced_accuracy", "null_mean", "null_sd"]].to_numpy()
    ).all():
        raise ValueError("Permutation controls contain non-finite values")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    contrasts = []
    frozen = metrics[metrics["regime"].eq("frozen")].copy()
    for (architecture, scheme), part in frozen.groupby(
        ["architecture", "train_test"]
    ):
        for first, second in CONTRASTS:
            contrasts.append(
                {
                    "architecture": architecture,
                    "regime": "frozen",
                    "label_budget": "none",
                    "train_test": scheme,
                    **paired_summary(
                        part,
                        ["base_seed"],
                        ["architecture", "regime", "label_budget", "train_test"],
                        first,
                        second,
                    ),
                }
            )
    finetuned = metrics[metrics["regime"].eq("finetuned")].copy()
    finetuned["finetune_seed"] = finetuned["train_test"].str.extract(
        r"split(\d+)"
    )[0].astype(int)
    for (architecture, budget), part in finetuned.groupby(
        ["architecture", "label_budget"]
    ):
        for first, second in CONTRASTS:
            contrasts.append(
                {
                    "architecture": architecture,
                    "regime": "finetuned",
                    "label_budget": budget,
                    "train_test": "paired_downstream_splits",
                    **paired_summary(
                        part,
                        ["base_seed", "finetune_seed"],
                        ["architecture", "regime", "label_budget"],
                        first,
                        second,
                    ),
                }
            )
    contrast_frame = pd.DataFrame(contrasts)
    contrast_frame.to_csv(OUT / "matched_pretraining_paired_contrasts.csv", index=False)

    perm_summary = (
        permutation.groupby(["architecture", "arm"], as_index=False)
        .agg(
            n_pretraining_seeds=("base_seed", "count"),
            observed_mean=("observed_balanced_accuracy", "mean"),
            observed_sd=("observed_balanced_accuracy", "std"),
            null_mean_of_means=("null_mean", "mean"),
            null_sd_mean=("null_sd", "mean"),
            min_seed_p=("p_ge_observed", "min"),
            max_seed_p=("p_ge_observed", "max"),
        )
    )
    perm_summary.to_csv(OUT / "matched_pretraining_permutation_summary.csv", index=False)

    geometry = embedding_geometry()
    geometry.to_csv(OUT / "matched_pretraining_embedding_geometry.csv", index=False)
    geom_summary = (
        geometry.groupby(["architecture", "arm"], as_index=False)
        .agg(
            effective_rank_mean=("effective_rank", "mean"),
            effective_rank_sd=("effective_rank", "std"),
            effective_rank_min=("effective_rank", "min"),
            effective_rank_max=("effective_rank", "max"),
            total_variance_mean=("embedding_total_variance", "mean"),
            total_variance_sd=("embedding_total_variance", "std"),
        )
    )
    geom_summary.to_csv(OUT / "matched_pretraining_embedding_geometry_summary.csv", index=False)

    png, pdf = plot_results(
        metrics, contrast_frame, permutation, geometry, metadata
    )
    manifest = []
    for path in sorted(WP7.glob("*")):
        if path.is_file() and path.suffix in {".pt", ".npy", ".csv", ".json"}:
            manifest.append(
                {
                    "path": str(path.relative_to(ROOT)),
                    "bytes": path.stat().st_size,
                    "sha256": file_sha256(path),
                }
            )
    (OUT / "wp7_source_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    report = {
        "status": "complete",
        "metrics_rows": len(metrics),
        "frozen_rows": int(len(frozen)),
        "finetuned_rows": int(len(finetuned)),
        "paired_contrast_rows": len(contrast_frame),
        "permutation_model_records": len(permutation),
        "embedding_records": len(geometry),
        "figure_png": str(png.relative_to(ROOT)),
        "figure_pdf": str(pdf.relative_to(ROOT)),
        "all_values_finite": True,
        "interpretation_boundary": (
            "Matched miniature causal mechanism ablation only; not a causal "
            "decomposition of full Geneformer or scGPT pretraining."
        ),
    }
    (OUT / "synthesis_status.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
