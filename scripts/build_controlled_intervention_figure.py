"""Main figure for fixed-weight input-layer mapping/tokenization interventions."""

from __future__ import annotations

import pathlib
import sys

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/manuscript_figures"
sys.path.insert(0, str(ROOT / "work/scripts"))
import build_manuscript_figures as bm  # noqa: E402
from audit_panel_alignment import require_matplotlib_panel_alignment  # noqa: E402


mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "savefig.dpi": 600,
    }
)


def finish(fig, name, axes):
    fig.tight_layout()
    fig.canvas.draw()
    require_matplotlib_panel_alignment(
        fig,
        json_out=str(OUT / f"{name}.alignment-layout.json"),
        overlay_svg=str(OUT / f"{name}.alignment.svg"),
        tolerance_pt=1.5,
        gutter_tolerance_pt=1.5,
        strict=True,
    )
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.svg")
    fig.savefig(OUT / f"{name}.tiff", dpi=600)
    fig.savefig(OUT / f"{name}.png", dpi=400)
    plt.close(fig)


POLICIES = [
    "ncbi_single",
    "gorth_single",
    "hcop_single",
    "hcop_primary_supported",
    "ncbi_matched_drop_hcop_gap",
    "ncbi_token_count_matched",
    "ncbi_protein_coding_only",
    "ncbi_hair_marker_ablated",
]
LABELS = [
    "NCBI single",
    "g:Orth single",
    "HCOP strict",
    "HCOP primary",
    "Matched drop",
    "Token matched",
    "Protein-only",
    "Marker-ablated",
]


def clean_policy(value):
    for prefix in ["geneformer_", "scgpt_"]:
        value = value.replace(prefix, "")
    return value


def main():
    summary = pd.read_csv(
        ROOT / "work/wp6/controlled/controlled_intervention_summary.csv"
    )
    deltas = pd.read_csv(
        ROOT / "work/wp6/controlled/controlled_intervention_paired_seed_deltas.csv"
    )
    summary["policy_clean"] = summary["policy"].map(clean_policy)
    deltas["policy_clean"] = deltas["policy"].map(clean_policy)

    fig = plt.figure(figsize=(7.2, 5.6))
    grid = fig.add_gridspec(2, 2, height_ratios=[1.15, 1], hspace=0.72, wspace=0.34)
    heat_ax = fig.add_subplot(grid[0, :])
    delta_axes = [fig.add_subplot(grid[1, 0]), fig.add_subplot(grid[1, 1])]

    rows = [
        ("geneformer", "logreg_balanced", "GF · logistic"),
        ("scgpt", "logreg_balanced", "scGPT · logistic"),
        ("geneformer", "knn5_cosine", "GF · KNN"),
        ("scgpt", "knn5_cosine", "scGPT · KNN"),
    ]
    matrix = []
    for model, classifier, _ in rows:
        part = summary[
            summary.model.eq(model) & summary.classifier.eq(classifier)
        ].set_index("policy_clean")
        matrix.append(part.loc[POLICIES, "balanced_accuracy_mean"].to_numpy() * 100)
    matrix = np.asarray(matrix)
    image = heat_ax.imshow(matrix, aspect="auto", vmin=93.5, vmax=100, cmap="YlGnBu")
    heat_ax.set_xticks(np.arange(len(LABELS)), LABELS, rotation=30, ha="right", rotation_mode="anchor")
    heat_ax.set_yticks(np.arange(len(rows)), [x[2] for x in rows])
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            color = "white" if matrix[i, j] > 98.2 else "black"
            heat_ax.text(j, i, f"{matrix[i, j]:.1f}", ha="center", va="center", fontsize=5.8, color=color)
    cbar = fig.colorbar(image, ax=heat_ax, fraction=0.025, pad=0.018)
    cbar.set_label("Balanced accuracy (%)")
    cbar.ax.tick_params(labelsize=6)
    heat_ax.set_title("Fixed weights, fixed cells and labels: audited input policy changes")
    bm.panel_label(heat_ax, "a")

    delta_policies = POLICIES[1:]
    y = np.arange(len(delta_policies))
    for ax, classifier, title, panel in [
        (delta_axes[0], "logreg_balanced", "Paired change · balanced logistic", "b"),
        (delta_axes[1], "knn5_cosine", "Paired change · cosine KNN", "c"),
    ]:
        for offset, model, color, label in [
            (-0.17, "geneformer", bm.TEAL, "Geneformer"),
            (0.17, "scgpt", bm.TAN, "scGPT"),
        ]:
            part = deltas[
                deltas.model.eq(model)
                & deltas.classifier.eq(classifier)
                & deltas.policy_clean.isin(delta_policies)
            ].set_index("policy_clean").loc[delta_policies]
            mean = part.delta_mean.to_numpy() * 100
            sd = part.delta_sd.to_numpy() * 100
            ax.errorbar(
                mean,
                y + offset,
                xerr=sd,
                fmt="o",
                ms=3.2,
                capsize=1.5,
                lw=0.8,
                color=color,
                label=label,
            )
        ax.axvline(0, color=bm.GREY, lw=0.7, ls="--")
        ax.set_yticks(y, [LABELS[i + 1] for i in range(len(delta_policies))])
        ax.invert_yaxis()
        ax.set_xlabel("Δ balanced accuracy (percentage points)")
        ax.set_title(title)
        ax.legend(loc="lower right", fontsize=5.5)
        bm.panel_label(ax, panel)
    delta_axes[0].set_xlim(-3.8, 3.3)
    delta_axes[1].set_xlim(-4.0, 3.3)

    summary.to_csv(OUT / "figure_controlled_interventions_summary_source.csv", index=False)
    deltas.to_csv(OUT / "figure_controlled_interventions_paired_source.csv", index=False)
    finish(fig, "figure6_controlled_input_interventions", [heat_ax, *delta_axes])


if __name__ == "__main__":
    main()
