"""Extended-data figures for baselines, module mapping loss, risk calibration."""

from __future__ import annotations

import pathlib
import sys

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score


ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "work/scripts"))
import build_manuscript_figures as bm
from audit_panel_alignment import require_matplotlib_panel_alignment


mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "savefig.dpi": 600,
    }
)


OUT = ROOT / "outputs" / "manuscript_figures_extended"
OUT.mkdir(parents=True, exist_ok=True)
bm.OUT = OUT


def finish(fig, name, axes):
    """Apply the final render-time alignment gate and publication exports."""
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


def ed1_baselines():
    base = pd.read_csv(ROOT / "work/wp6/baselines/conventional_baselines_metrics.csv")
    base_by_direction = pd.read_csv(
        ROOT / "work/wp6/baselines/conventional_baselines_metrics_raw.csv"
    )
    foundation = pd.read_csv(ROOT / "work/wp3/wp3_utricle_metrics.csv")
    foundation = foundation[foundation.classifier.eq("logreg_balanced")]
    scanvi_model = "scanvi_B_nlayers2_latent30_150_100"
    scanvi = pd.read_csv(
        ROOT / "work/wp6/baselines/scanvi_nlayers2_latent30_150_100/scanvi_metrics.csv"
    )
    scanvi_predictions = pd.read_csv(
        ROOT / "work/wp6/baselines/scanvi_predictions.csv.gz"
    )
    mapping = {
        "Geneformer_V2_104M": "Geneformer",
        "scGPT_whole_human": "scGPT",
        "pca50_hvg2000_logreg": "PCA+logistic",
        "hvg2000_logreg": "HVG+logistic",
        "hvg2000_knn5_cosine": "HVG-KNN",
        "marker_score_nearest_centroid": "Marker score",
        scanvi_model: "scANVI long",
    }
    colors = [bm.TEAL, bm.TAN, bm.NAVY, bm.GREEN, bm.GOLD, bm.GREY, bm.BROWN]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.9))
    ax = axes[0]
    schemes = ["stratified5", "leave_one_sample"]
    x = np.arange(2)
    width = 0.105
    for k, (m, label) in enumerate(mapping.items()):
        vals = []
        for scheme in schemes:
            if m == scanvi_model:
                v = scanvi[scanvi.scheme.eq(scheme)].balanced_accuracy.iloc[0]
            elif m in foundation.model.unique():
                v = foundation[(foundation.model == m) & (foundation.scheme == scheme)].balanced_accuracy.iloc[0]
            else:
                v = base[(base.model == m) & (base.scheme == scheme)].balanced_accuracy.iloc[0]
            vals.append(v * 100)
        ax.bar(x + (k - 3) * width, vals, width, color=colors[k], label=label)
    ax.set_xticks(x, ["Random 5-fold", "Leave one sample"])
    ax.set_ylim(65, 100)
    ax.set_ylabel("Balanced accuracy (%)")
    ax.set_title("Within-domain conventional baselines")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=4, fontsize=5.0)
    bm.panel_label(ax, "a")

    ax = axes[1]
    groups = ["Geneformer", "scGPT", "PCA+logistic", "HVG+logistic", "HVG-KNN", "Marker score", "scANVI long"]
    models = ["Geneformer_V2_104M", "scGPT_whole_human", "pca50_hvg2000_logreg", "hvg2000_logreg", "hvg2000_knn5_cosine", "marker_score_nearest_centroid", scanvi_model]
    xx = np.arange(2)
    w = 0.105
    for k, (m, label) in enumerate(zip(models, groups)):
        vals = []
        for direction in ["od_to_vs", "vs_to_od"]:
            if m == scanvi_model:
                part = scanvi_predictions[
                    scanvi_predictions.scheme.eq("cross_condition")
                    & scanvi_predictions.train_test.eq(direction)
                ]
                v = balanced_accuracy_score(part.true_label, part.predicted_label)
            elif m in foundation.model.unique():
                v = foundation[(foundation.model == m) & (foundation.scheme == "cross_condition") & (foundation.train_test == direction)].balanced_accuracy.iloc[0]
            else:
                v = base_by_direction[
                    (base_by_direction.model == m)
                    & (base_by_direction.scheme == "cross_condition")
                    & (base_by_direction.train_test == direction)
                ].balanced_accuracy.iloc[0]
            vals.append(v * 100)
        ax.bar(xx + (k - 3) * w, vals, w, color=colors[k], label=label)
    ax.set_xticks(xx, ["od→vs", "vs→od"])
    ax.set_ylim(30, 100)
    ax.set_ylabel("Balanced accuracy (%)")
    ax.set_title("Condition-direction transfer")
    bm.panel_label(ax, "b")

    ax = axes[2]
    comp = pd.read_csv(ROOT / "work/wp6/baselines/foundation_vs_baseline_paired_bootstrap.csv")
    comp = comp[comp.baseline.eq("hvg2000_logreg")]
    comp = comp[comp.foundation_model.eq("Geneformer_V2_104M")]
    order = [
        ("stratified5", ""),
        ("leave_one_sample", ""),
        ("cross_condition", "od_to_vs"),
        ("cross_condition", "vs_to_od"),
    ]
    labels = ["Random", "Leave sample", "od→vs", "vs→od"]
    selected = []
    for scheme, direction in order:
        part = comp[comp.scheme.eq(scheme)]
        if direction:
            part = part[part.direction.eq(direction)]
        if len(part) != 1:
            raise ValueError(
                f"Expected one paired contrast for {scheme}/{direction}, got {len(part)}"
            )
        selected.append(part.iloc[0])
    comp = pd.DataFrame(selected).reset_index(drop=True)
    values = comp.delta_foundation_minus_baseline.to_numpy() * 100
    lo = comp.delta_lo95.to_numpy() * 100
    hi = comp.delta_hi95.to_numpy() * 100
    yy = np.arange(len(values))
    ax.errorbar(values, yy, xerr=[values - lo, hi - values], fmt="o", color=bm.NAVY, capsize=2)
    ax.axvline(0, color=bm.GREY, lw=0.7, ls="--")
    ax.set_yticks(yy, labels)
    ax.invert_yaxis()
    ax.set_xlabel("Geneformer − HVG-logistic (pp)")
    ax.set_title("Paired performance contrast")
    bm.panel_label(ax, "c")
    fig.subplots_adjust(bottom=0.34)
    base.to_csv(OUT / "ed1_conventional_baselines_source.csv", index=False)
    comp.to_csv(OUT / "ed1_paired_contrast_source.csv", index=False)
    finish(fig, "extended_data_1_conventional_baselines", axes)


def ed2_modules():
    mod = pd.read_csv(ROOT / "work/wp6/modules/module_mapping_summary.csv")
    adj = pd.read_csv(ROOT / "work/wp6/modules/adjusted_module_hcop_loss_logistic.csv")
    bio = pd.read_csv(ROOT / "work/wp6/modules/biotype_mapping_summary.csv")
    labels = {
        "mechanotransduction": "Mechanotransduction",
        "ihc_ohc_maturation": "IHC/OHC maturation",
        "synapse_ion_channels": "Synapse / ion channels",
        "development_transcription": "Development / TFs",
        "classic_hair_markers": "Classic hair markers",
        "hereditary_deafness_panelapp": "Hereditary deafness panel",
    }
    order = list(labels)
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.45))
    ax = axes[0]
    y = np.arange(len(order))
    strict = mod[mod.resource_policy.eq("HCOP_strict_single")].set_index("module").loc[order].expression_fraction_mapped * 100
    primary = mod[mod.resource_policy.eq("HCOP_primary_supported")].set_index("module").loc[order].expression_fraction_mapped * 100
    ax.barh(y - 0.18, strict, 0.34, color=bm.TAN, label="Strict single")
    ax.barh(y + 0.18, primary, 0.34, color=bm.TEAL, label="Primary-supported")
    ax.set_yticks(y, [labels[x] for x in order])
    ax.invert_yaxis()
    ax.set_xlim(0, 105)
    ax.set_xlabel("Expression retained (%)")
    ax.set_title("Module-specific mapping policy")
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.48, -0.18),
        ncol=2,
        fontsize=5.5,
    )
    bm.panel_label(ax, "a")

    ax = axes[1]
    part = adj.set_index("module").loc[order]
    vals = part.odds_ratio_hcop_single_mapping.to_numpy()
    lo = part.or_lo95.to_numpy()
    hi = part.or_hi95.to_numpy()
    ax.errorbar(vals, y, xerr=[vals - lo, hi - vals], fmt="o", color=bm.NAVY, capsize=2)
    ax.axvline(1, color=bm.GREY, lw=0.7, ls="--")
    ax.set_xscale("log")
    ax.set_xlabel("Adjusted odds ratio for HCOP single mapping")
    ax.set_title("Expression/length-adjusted mapping")
    ax.set_yticks(y, [""] * len(y))
    ax.invert_yaxis()
    bm.panel_label(ax, "b")

    ax = axes[2]
    bts = ["protein-coding", "ncRNA", "pseudo", "unknown"]
    b = bio.set_index("biotype").loc[bts]
    x = np.arange(len(bts))
    ax.bar(x - 0.18, b.hcop_single_expression_fraction * 100, 0.34, color=bm.TAN, label="Strict single")
    ax.bar(x + 0.18, b.hcop_primary_expression_fraction * 100, 0.34, color=bm.TEAL, label="Primary-supported")
    ax.set_xticks(x, ["Protein\ncoding", "ncRNA", "Pseudo", "Unknown"])
    ax.set_ylim(0, 105)
    ax.set_ylabel("Expression retained (%)")
    ax.set_title("Biotype-specific rescue")
    bm.panel_label(ax, "c")
    fig.subplots_adjust(left=0.26, bottom=0.30, wspace=0.45)
    mod.to_csv(OUT / "ed2_module_retention_source.csv", index=False)
    adj.to_csv(OUT / "ed2_adjusted_module_or_source.csv", index=False)
    bio.to_csv(OUT / "ed2_biotype_retention_source.csv", index=False)
    finish(fig, "extended_data_2_module_mapping_loss", axes)


def ed3_risk():
    d = pd.read_csv(ROOT / "work/wp6/risk_score/composite_risk_validation_metrics.csv")
    labels = []
    short_validation = {
        "utricle_leave_one_sample": "utricle leave sample",
        "tissue_to_organoid": "tissue→organoid",
        "organoid_to_tissue": "organoid→tissue",
    }
    for model, val in zip(d.model, d.validation):
        labels.append(
            ("GF · " if model.startswith("Geneformer") else "scGPT · ")
            + short_validation.get(val, val.replace("_", " "))
        )
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    y = np.arange(len(d))
    for ax, metric, higher, title, ylabel in [
        (axes[0], "auroc", True, "Discrimination", "AUROC"),
        (axes[1], "brier", False, "Probability error", "Brier score"),
    ]:
        risk = d[f"risk_{metric}"].to_numpy()
        simple = d[f"simple_{metric}"].to_numpy()
        ax.barh(y - 0.18, risk, 0.34, color=bm.TEAL, label="Composite risk")
        ax.barh(y + 0.18, simple, 0.34, color=bm.TAN, label="Simple 1 − max probability")
        ax.set_yticks(y, labels)
        ax.invert_yaxis()
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(loc="upper center", ncol=2, fontsize=5.5)
    axes[0].set_xlim(0.5, 1.02)
    axes[0].set_ylim(5.7, -0.75)
    axes[1].set_xlim(0, 0.46)
    axes[1].set_ylim(5.7, -0.75)
    axes[1].set_yticklabels([])
    bm.panel_label(axes[0], "a")
    bm.panel_label(axes[1], "b")
    fig.subplots_adjust(
        left=0.25,
        right=0.99,
        bottom=0.15,
        top=0.86,
        wspace=0.18,
    )
    d.to_csv(OUT / "ed3_risk_validation_source.csv", index=False)
    finish(fig, "extended_data_3_risk_calibration", axes)


if __name__ == "__main__":
    ed1_baselines()
    ed2_modules()
    ed3_risk()
    print("Built extended-data figures in", OUT)
