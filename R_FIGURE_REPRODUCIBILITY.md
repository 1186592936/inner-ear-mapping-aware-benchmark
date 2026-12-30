# R-redrawn manuscript figure contract

All publication figures were drawn in R 4.6.2 with `ggplot2`, `patchwork`, `svglite`, `ragg`, and base-PDF export. The common style uses Arial text, black or white text only, a shared teal/orange/gray/mustard/purple evidence palette, a white background, thin black axes, and a 5 pt minimum rendered glyph size.

## Main figures

1. **Mapping architecture**: 100% stacked gene-pipeline bars, a hair/non-hair dumbbell plot, and a signed ortholog-policy bar chart.
2. **Input interventions**: accuracy heatmap plus matched logistic and cosine-KNN seed trajectories.
3. **Transportability envelope**: task-by-method quantitative heatmap.
4. **Supervised adaptation**: label-budget area ribbons, paired head-to-full slopes, and native-context dot plots.
5. **Cell-level representability**: overlapping density areas plus a model-paired diverging dumbbell chart.

## Extended Data figures

1. **Conventional baselines**: interval dot plot and diverging paired-contrast bars.
2. **Module mapping loss**: policy-by-module heatmap, adjusted-odds-ratio lollipop plot, and biotype slope chart.
3. **Risk calibration**: AUROC dumbbell chart and Brier/ECE bubble panels.
4. **Developmental replication**: stacked area composition, stage heatmap, and area-trajectory AUROC.
5. **Human transfer**: bubble interval chart, paired within-domain/directed slopes, and hair-cell F1 diverging bars.
6. **Independent adult utricle**: performance bubble heatmap, condition dot plot, and donor-proxy holdout lines.
7. **Matched pretraining**: geometry dot-range plot, frozen-transfer trajectories, full-adaptation ribbons, and label-permutation dot plot.
8. **Cross-tissue portability**: heart transcriptome visibility decomposition, matched foundation-model and baseline performance across five split scenarios, and a Geneformer/scGPT cardiac cell-type visibility dumbbell plot.

The PNG images embedded in manuscript v24 are byte-identical to the corresponding R exports. PDF/SVG/TIFF/PNG versions, source scripts, alignment manifests, source validation, PDF text audits, and collision audits are retained in `outputs/r_figures_v1/`.
