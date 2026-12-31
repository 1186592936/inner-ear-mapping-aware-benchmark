if (!exists("base_theme", inherits = TRUE)) {
  args_full <- commandArgs(trailingOnly = FALSE)
  file_arg <- args_full[grepl("^--file=", args_full)]
  script_dir <- dirname(normalizePath(sub("^--file=", "", file_arg[[1]])))
  if (dir.exists(file.path(getwd(), "work", "r_libs"))) {
    .libPaths(c(normalizePath(file.path(getwd(), "work", "r_libs")), .libPaths()))
  }
  source(file.path(script_dir, "common.R"))
}

build_checkpoint_expansion_figure <- function() {
  human <- read_source(
    "work/wp10_checkpoint_expansion/evaluation/expanded_checkpoint_human1677_metrics.csv"
  )
  human <- human[
    grepl("logreg_balanced$", model) &
      scheme %in% c("stratified5", "leave_one_sample") &
      train_test == "combined"
  ]
  human[, model_clean := sub("\\|logreg_balanced$", "", model)]
  human[, ba := balanced_accuracy * 100]
  wide <- dcast(human, model_clean ~ scheme, value.var = "ba")
  setnames(wide, c("stratified5", "leave_one_sample"), c("random", "leave_sample"))
  setorder(wide, random)
  wide[, model_clean := factor(model_clean, levels = model_clean)]
  long <- data.table::melt(
    wide, id.vars = "model_clean",
    measure.vars = c("random", "leave_sample"),
    variable.name = "scheme", value.name = "ba"
  )
  scheme_labels <- c(random = "Random five-fold", leave_sample = "Leave-one-sample")
  long[, scheme := factor(scheme_labels[as.character(scheme)], levels = unname(scheme_labels))]
  p_a <- ggplot() +
    geom_segment(
      data = wide,
      aes(x = random, xend = leave_sample, y = model_clean, yend = model_clean),
      colour = "#9A9A9A", linewidth = 0.6
    ) +
    geom_point(
      data = long,
      aes(x = ba, y = model_clean, fill = scheme, shape = scheme),
      size = 2.35, colour = "black", stroke = 0.24
    ) +
    scale_fill_manual(
      values = c("Random five-fold" = PAL$primary, "Leave-one-sample" = PAL$scgpt),
      name = NULL
    ) +
    scale_shape_manual(values = c("Random five-fold" = 21, "Leave-one-sample" = 22), name = NULL) +
    scale_x_continuous(limits = c(72, 92), breaks = seq(72, 92, 4)) +
    labs(
      title = "Human raw-UMI frozen transfer",
      x = "Balanced accuracy (%)", y = NULL, tag = "A"
    ) +
    theme_pub +
    theme(
      axis.text.y = element_text(size = 5.7),
      legend.position = "bottom",
      plot.title = element_text(size = 7.3)
    )

  paired <- read_source(
    "work/wp10_checkpoint_expansion/evaluation/expanded_checkpoint_paired_bootstrap.csv"
  )
  paired <- paired[
    dataset == "GSE207817 human raw UMI" &
      classifier == "logreg_balanced"
  ]
  scheme_labels_b <- c(
    stratified5 = "Random",
    leave_one_sample = "Leave-sample",
    cross_condition = "Condition"
  )
  paired[, scheme_label := factor(scheme_labels_b[scheme], levels = unname(scheme_labels_b))]
  paired[, contrast := paste(candidate, "vs", anchor)]
  paired[, family := fifelse(grepl("^Geneformer", candidate), "Geneformer", "scGPT")]
  p_b <- ggplot(
    paired,
    aes(x = delta_pp, y = contrast, colour = family, shape = scheme_label)
  ) +
    geom_vline(xintercept = 0, colour = "black", linewidth = 0.35) +
    geom_errorbarh(
      aes(xmin = ci95_low_pp, xmax = ci95_high_pp),
      height = 0.16, linewidth = 0.55
    ) +
    geom_point(size = 2.1, fill = "white", stroke = 0.42) +
    scale_colour_manual(
      values = c("Geneformer" = PAL$geneformer, "scGPT" = PAL$scgpt),
      name = NULL
    ) +
    scale_shape_manual(
      values = c("Random" = 21, "Leave-sample" = 22, "Condition" = 23),
      name = NULL
    ) +
    labs(
      title = "Paired checkpoint contrasts",
      x = "Balanced-accuracy difference (percentage points)", y = NULL, tag = "B"
    ) +
    theme_pub +
    theme(
      axis.text.y = element_text(size = 5.3),
      legend.position = "bottom",
      legend.direction = "horizontal",
      plot.title = element_text(size = 7.3)
    ) +
    guides(colour = guide_legend(nrow = 1), shape = guide_legend(nrow = 1))

  mouse <- read_source(
    "work/wp10_checkpoint_expansion/evaluation/expanded_checkpoint_mouse301_metrics.csv"
  )
  mouse <- mouse[train_test == "combined" | is.na(train_test)]
  mouse[, classifier_clean := fifelse(
    grepl("logreg_balanced$", model), "Balanced logistic", "Cosine KNN5"
  )]
  mouse[, model_clean := sub("\\|(logreg_balanced|knn5_cosine)$", "", model)]
  mouse[, ba := balanced_accuracy * 100]
  model_levels <- mouse[
    classifier_clean == "Balanced logistic"
  ][order(ba), model_clean]
  mouse[, model_clean := factor(model_clean, levels = model_levels)]
  p_c <- ggplot(
    mouse,
    aes(x = ba, y = model_clean, fill = classifier_clean, shape = classifier_clean)
  ) +
    geom_segment(
      data = mouse[, .(lo = min(ba), hi = max(ba)), by = model_clean],
      aes(x = lo, xend = hi, y = model_clean, yend = model_clean),
      inherit.aes = FALSE, colour = "#A0A0A0", linewidth = 0.55
    ) +
    geom_point(size = 2.2, colour = "black", stroke = 0.22) +
    scale_fill_manual(
      values = c("Balanced logistic" = PAL$hvg_logistic, "Cosine KNN5" = PAL$hvg_knn),
      name = NULL
    ) +
    scale_shape_manual(values = c("Balanced logistic" = 21, "Cosine KNN5" = 24), name = NULL) +
    scale_x_continuous(limits = c(25, 80), breaks = seq(30, 80, 10)) +
    labs(
      title = "Mouse 301-cell checkpoint transfer",
      x = "Balanced accuracy (%)", y = NULL, tag = "C"
    ) +
    theme_pub +
    theme(
      axis.text.y = element_text(size = 5.6),
      legend.position = "bottom",
      plot.title = element_text(size = 7.3)
    )

  top <- p_a | p_b
  figure <- top / p_c +
    plot_layout(heights = c(1.08, 1.0), widths = c(1.0, 1.12))
  finish_figure(
    figure,
    "supplementary_figure_s9_expanded_checkpoints",
    6.46, 5.15
  )
}

build_checkpoint_expansion_figure()
