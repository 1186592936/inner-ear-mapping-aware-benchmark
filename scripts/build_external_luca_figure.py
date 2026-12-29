"""Independent adult human utricle external validation figure."""

from __future__ import annotations

import pathlib
import sys

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/manuscript_figures"
DATA = ROOT / "work/wp6/external_luca"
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


def main():
    external = pd.read_csv(DATA / "external_transfer_metrics.csv")
    groups = pd.read_csv(DATA / "external_group_metrics.csv")
    samples = pd.read_csv(DATA / "external_leave_sample_metrics.csv")
    scanvi_groups = pd.read_csv(DATA / "external_scanvi_group_metrics.csv")
    scanvi_all = scanvi_groups[scanvi_groups["group"].eq("all")].copy()
    scanvi_all["model"] = "scANVI_B"
    scanvi_all["evaluation"] = "source_GSE207817_to_external_Luca"
    external = pd.concat(
        [external, scanvi_all[external.columns]], ignore_index=True
    )
    scanvi_groups = scanvi_groups[scanvi_groups["group"].ne("all")].copy()
    scanvi_groups["model"] = "scANVI_B"
    groups = pd.concat(
        [groups, scanvi_groups[groups.columns]], ignore_index=True
    )
    models = ["HVG2000_logistic", "geneformer", "scgpt", "scANVI_B"]
    labels = ["HVG-logistic", "Geneformer", "scGPT", "scANVI"]
    colors = [bm.GREEN, bm.TEAL, bm.TAN, bm.BROWN]
    short_samples = {
        "GSM7805921_time0_2": "Time0 sample",
        "GSM7805922_control_1": "Control sample",
        "GSM7805925_treated_2": "Treated sample",
    }
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.0))

    ax = axes[0]
    x = np.arange(len(models))
    values = [
        external.set_index("model").loc[m, "balanced_accuracy"] * 100
        for m in models
    ]
    ax.bar(x, values, 0.62, color=colors)
    for xi, value in zip(x, values):
        ax.text(xi, value + 1.0, f"{value:.1f}", ha="center", va="bottom", fontsize=6)
    ax.set_xticks(x, labels, rotation=20, ha="right", rotation_mode="anchor")
    ax.set_ylim(70, 86)
    ax.set_ylabel("Balanced accuracy (%)")
    ax.set_title("Source → independent cohort")
    bm.panel_label(ax, "a")

    ax = axes[1]
    conditions = ["Time0", "Control", "Treated"]
    xx = np.arange(len(conditions))
    width = 0.19
    for k, (m, label, color) in enumerate(zip(models, labels, colors)):
        part = groups[groups.model.eq(m)].set_index("group")
        vals = [part.loc[c, "balanced_accuracy"] * 100 for c in conditions]
        ax.bar(xx + (k - 1.5) * width, vals, width, color=color, label=label)
    ax.set_xticks(xx, conditions)
    ax.set_ylim(40, 105)
    ax.set_ylabel("Balanced accuracy (%)")
    ax.set_title("External condition strata")
    bm.panel_label(ax, "b")

    ax = axes[2]
    sample_order = list(short_samples)
    xx = np.arange(len(sample_order))
    for k, (m, label, color) in enumerate(zip(models[:3], labels[:3], colors[:3])):
        part = samples[samples.model.eq(m)].set_index("held_out_sample")
        vals = [part.loc[s, "balanced_accuracy"] * 100 for s in sample_order]
        ax.bar(xx + (k - 1) * width, vals, width, color=color, label=label)
    ax.set_xticks(xx, list(short_samples.values()), rotation=20, ha="right", rotation_mode="anchor")
    ax.set_ylim(40, 105)
    ax.set_ylabel("Balanced accuracy (%)")
    ax.set_title("Leave one deposited sample out")
    handles, labels_ = axes[1].get_legend_handles_labels()
    fig.legend(
        handles,
        labels_,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.015),
        ncol=4,
        frameon=False,
        fontsize=6,
    )
    bm.panel_label(ax, "c")
    fig.subplots_adjust(bottom=0.33, wspace=0.42)
    external.to_csv(OUT / "figure7_external_source_to_target_source.csv", index=False)
    groups.to_csv(OUT / "figure7_external_group_source.csv", index=False)
    samples.to_csv(OUT / "figure7_external_leave_sample_source.csv", index=False)
    finish(fig, "figure7_independent_adult_utricle_external", axes)


if __name__ == "__main__":
    main()
