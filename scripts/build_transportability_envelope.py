"""Transportability Envelope: rankings across tasks, laboratories and domains."""

from __future__ import annotations

import json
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


def main():
    hiedra_scanvi = ROOT / "work/wp6/external_hiedra/external_scanvi_metrics.csv"
    hiedra_value = (
        float(pd.read_csv(hiedra_scanvi)["balanced_accuracy"].iloc[0]) * 100
        if hiedra_scanvi.exists()
        else np.nan
    )
    rows = [
        ("GSE207817\nleave sample", 93.26, 82.65, 86.03, 79.57, 92.15),
        ("Tissue→organoid", 47.68, 49.23, 66.88, 61.52, 72.15),
        ("Organoid→tissue", 23.24, 82.26, 80.93, 74.43, 80.48),
        ("GSE207817→Luca adult", 80.63, np.nan, 81.81, 80.88, 84.21),
        ("Luca→GSE207817", 98.70, np.nan, 89.40, 94.30, 97.45),
        ("GSE207817→HIEDRA fetal", 95.59, np.nan, 95.46, 88.35, hiedra_value),
    ]
    columns = ["HVG-logistic", "HVG-KNN", "Geneformer", "scGPT", "scANVI"]
    frame = pd.DataFrame(rows, columns=["task"] + columns).set_index("task")
    frame.to_csv(OUT / "transportability_envelope_source.csv")
    matrix = frame.to_numpy(float)
    masked = np.ma.masked_invalid(matrix)
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    cmap = mpl.colormaps["YlGnBu"].copy()
    cmap.set_bad("#E6E8EA")
    image = ax.imshow(masked, aspect="auto", vmin=40, vmax=100, cmap=cmap)
    ax.set_xticks(np.arange(len(columns)), columns, rotation=25, ha="right", rotation_mode="anchor")
    ax.set_yticks(np.arange(len(frame.index)), frame.index)
    for i in range(matrix.shape[0]):
        valid = matrix[i, np.isfinite(matrix[i])]
        best = np.nanmax(valid)
        for j in range(matrix.shape[1]):
            value = matrix[i, j]
            if not np.isfinite(value):
                ax.text(j, i, "n/a", ha="center", va="center", fontsize=6.5, color=bm.GREY)
                continue
            color = "white" if value > 77 else "black"
            text = f"{value:.1f}"
            if np.isclose(value, best):
                text += " *"
            ax.text(
                j,
                i,
                text,
                ha="center",
                va="center",
                fontsize=7,
                color=color,
                fontweight="bold" if np.isclose(value, best) else "normal",
            )
    colorbar = fig.colorbar(image, ax=ax, fraction=0.028, pad=0.02)
    colorbar.set_label("Balanced accuracy (%)")
    colorbar.ax.tick_params(labelsize=6)
    ax.set_title("Transportability envelope: ranking changes with domain and adaptation")
    fig.tight_layout()
    fig.canvas.draw()
    require_matplotlib_panel_alignment(
        fig,
        json_out=str(OUT / "transportability_envelope.alignment-layout.json"),
        overlay_svg=str(OUT / "transportability_envelope.alignment.svg"),
        tolerance_pt=1.5,
        gutter_tolerance_pt=1.5,
        strict=False,
    )
    for ext, kwargs in [
        ("pdf", {}),
        ("svg", {}),
        ("tiff", {"dpi": 600}),
        ("png", {"dpi": 400}),
    ]:
        fig.savefig(OUT / f"transportability_envelope.{ext}", **kwargs)
    plt.close(fig)


if __name__ == "__main__":
    main()
