if (!exists("base_theme", inherits = TRUE)) {
  args_full <- commandArgs(trailingOnly = FALSE)
  file_arg <- args_full[grepl("^--file=", args_full)]
  script_dir <- dirname(normalizePath(sub("^--file=", "", file_arg[[1]])))
  if (dir.exists(file.path(getwd(), "work", "r_libs"))) {
    .libPaths(c(normalizePath(file.path(getwd(), "work", "r_libs")), .libPaths()))
  }
  source(file.path(script_dir, "common.R"))
}

build_cross_tissue_figure <- function() {
  model_labels <- c(
    Geneformer_gc30M = "Geneformer-30M",
    Geneformer_gc104M = "Geneformer-V2-104M",
    scGPT_whole_human = "scGPT whole-human",
    scGPT_census = "scGPT Census"
  )
  category_labels <- c(
    visible = "Visible",
    resolved_outside_vocabulary = "Resolved, outside vocabulary",
    mapped_without_model_identifier = "Mapped, no model identifier",
    symbol_or_identifier_unresolved = "Unresolved"
  )
  category_cols <- c(
    "Visible" = PAL$primary,
    "Resolved, outside vocabulary" = PAL$hvg_knn,
    "Mapped, no model identifier" = PAL$accent,
    "Unresolved" = PAL$neutral
  )

  gene <- read_source("work/wp9_cross_tissue/heart_gene_visibility_summary.csv")
  gene[, `:=`(
    model = factor(unname(model_labels[model]), levels = rev(unname(model_labels))),
    category = factor(unname(category_labels[category]), levels = unname(category_labels))
  )]
  gene[, text_col := contrast_text(unname(category_cols[as.character(category)]))]
  gene[, label := ifelse(percent_genes >= 8, sprintf("%.2f", percent_genes), "")]
  p_a <- ggplot(gene, aes(x = percent_genes, y = model, fill = category)) +
    geom_col(
      width = 0.68, colour = "black", linewidth = 0.18,
      position = position_stack(reverse = TRUE)
    ) +
    geom_text(
      aes(label = label, colour = text_col),
      position = position_stack(vjust = 0.5, reverse = TRUE),
      family = FONT, size = 2.05
    ) +
    scale_colour_identity() +
    scale_fill_manual(values = category_cols, name = NULL) +
    scale_x_continuous(
      limits = c(0, 100), breaks = seq(0, 100, 25),
      expand = expansion(mult = c(0, 0.01))
    ) +
    labs(
      title = "Heart transcriptome visibility",
      x = "Detected genes (%)", y = NULL, tag = "A"
    ) +
    theme_pub +
    theme(
      legend.position = "bottom",
      legend.direction = "horizontal",
      legend.text = element_text(size = 5.2),
      plot.title = element_text(size = 7.3)
    ) +
    guides(fill = guide_legend(nrow = 2, byrow = TRUE))

  benchmark <- read_source("work/wp9_cross_tissue/cross_tissue_all_summary.csv")
  method_labels <- c(
    "HVG-logistic" = "HVG-logistic",
    "PCA50-HVG-logistic" = "PCA50-logistic",
    "HVG-KNN" = "HVG-KNN",
    "geneformer-frozen-logistic" = "Geneformer",
    "scgpt-frozen-logistic" = "scGPT"
  )
  benchmark <- benchmark[method %in% names(method_labels)]
  benchmark[, method_label := factor(unname(method_labels[method]), levels = unname(method_labels))]
  benchmark[, split_label := fifelse(
    dataset == "heart",
    fifelse(
      split_type == "random_stratified5", "Heart: random",
      fifelse(split_type == "leave_donor_group5", "Heart: donor", "Heart: source")
    ),
    fifelse(split_type == "random_stratified5", "PBMC: random", "PBMC: batch")
  )]
  split_levels <- c("PBMC: batch", "PBMC: random", "Heart: source", "Heart: donor", "Heart: random")
  benchmark[, split_label := factor(split_label, levels = split_levels)]
  benchmark[, ba := balanced_accuracy_mean * 100]
  ranges <- benchmark[, .(lo = min(ba), hi = max(ba)), by = split_label]
  method_cols <- c(
    "HVG-logistic" = PAL$hvg_logistic,
    "PCA50-logistic" = PAL$scgpt,
    "HVG-KNN" = PAL$hvg_knn,
    "Geneformer" = PAL$geneformer,
    "scGPT" = "#B94E48"
  )
  method_shapes <- c(
    "HVG-logistic" = 21, "PCA50-logistic" = 22, "HVG-KNN" = 23,
    "Geneformer" = 21, "scGPT" = 22
  )
  p_b <- ggplot() +
    geom_segment(
      data = ranges,
      aes(x = lo, xend = hi, y = split_label, yend = split_label),
      colour = "#B8B8B8", linewidth = 0.55
    ) +
    geom_point(
      data = benchmark,
      aes(x = ba, y = split_label, fill = method_label, shape = method_label),
      position = position_dodge(width = 0.63),
      size = 2.3, colour = "black", stroke = 0.25
    ) +
    scale_fill_manual(values = method_cols, name = NULL) +
    scale_shape_manual(values = method_shapes, name = NULL) +
    scale_x_continuous(limits = c(50, 100), breaks = seq(50, 100, 10)) +
    labs(
      title = "Matched cross-tissue evaluation",
      x = "Balanced accuracy (%)", y = NULL, tag = "B"
    ) +
    theme_pub +
    theme(
      legend.position = "bottom",
      legend.direction = "horizontal",
      legend.text = element_text(size = 5.1),
      plot.title = element_text(size = 7.3)
    ) +
    guides(fill = guide_legend(nrow = 2, byrow = TRUE), shape = guide_legend(nrow = 2, byrow = TRUE))

  groups <- read_source("work/wp9_cross_tissue/heart_visibility_groups.csv")
  groups <- groups[
    group_column == "cell_type" &
      model %in% c("Geneformer_gc104M", "scGPT_whole_human") &
      group %in% c(
        "Ventricular_Cardiomyocyte", "Endothelial", "Pericytes", "Fibroblast",
        "Atrial_Cardiomyocyte", "Myeloid", "Lymphoid", "Smooth_muscle_cells",
        "Neuronal", "Adipocytes"
      )
  ]
  groups[, model_label := fifelse(model == "Geneformer_gc104M", "Geneformer", "scGPT")]
  groups[, visible_pct := visible_expression_mean * 100]
  wide <- dcast(groups, group ~ model_label, value.var = "visible_pct")
  setorder(wide, Geneformer)
  wide[, group := factor(group, levels = group)]
  long <- data.table::melt(
    wide, id.vars = "group",
    measure.vars = c("Geneformer", "scGPT"),
    variable.name = "model", value.name = "visible_pct"
  )
  p_c <- ggplot() +
    geom_segment(
      data = wide,
      aes(x = Geneformer, xend = scGPT, y = group, yend = group),
      colour = "#9B9B9B", linewidth = 0.55
    ) +
    geom_point(
      data = long,
      aes(x = visible_pct, y = group, fill = model, shape = model),
      size = 2.0, colour = "black", stroke = 0.22
    ) +
    scale_fill_manual(
      values = c("Geneformer" = PAL$geneformer, "scGPT" = PAL$scgpt),
      name = NULL
    ) +
    scale_shape_manual(values = c("Geneformer" = 21, "scGPT" = 22), name = NULL) +
    scale_x_continuous(limits = c(65, 100), breaks = seq(65, 100, 5)) +
    labs(
      title = "Cardiac cell-type visibility",
      x = "Mean expression-weighted visibility (%)", y = NULL, tag = "C"
    ) +
    theme_pub +
    theme(
      axis.text.y = element_text(size = 5.4),
      legend.position = "bottom",
      legend.direction = "horizontal",
      plot.title = element_text(size = 7.3)
    )

  top <- p_a | p_b
  figure <- top / p_c +
    plot_layout(heights = c(1.05, 1.0), widths = c(1, 1))
  finish_figure(
    figure,
    "supplementary_figure_s8_cross_tissue_portability",
    6.46, 5.25
  )
}

build_cross_tissue_figure()
